import sys
import os
# Get the absolute path to the project root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import os
os.environ['MUJOCO_GL'] = 'egl'
import cv2
import hydra
import torch
import time
import gatr
import random
import collections
import numpy as np
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from diffusers.optimization import get_scheduler

from training.base_training import BaseTraining
from policy.hybrid_gatr.hybrid_transformer_state_nsim import HybridTransformerStateDiffPolicyNoiseSim
from dataset.pga_state_dataset import PGAStateDataset
from training.utils import save_video_from_tensor
from scipy.spatial.transform import Rotation as R

# Use absolute import path
import sys
sys.path.insert(0, project_root)
from utils.robosuite_env_wrappers import RobosuiteStateOnlyEnvWrapper
from utils.robosuite_utils import convert_to_quaternion_action, convert_to_axis_angle_action

from accelerate import Accelerator, DistributedDataParallelKwargs

def normalize_data_given_bounds(data, low, high):
    return 2 * (data - low) / (high - low) - 1

def denormalize_data_given_bounds(data, low, high):
    return (data + 1) * (high - low) / 2 + low


class HybridTransformerStateNoiseSimulationTraining(BaseTraining):
    def __init__(self, cfg):
        super().__init__(cfg)
        
        self.dataset = PGAStateDataset(dataset_path=self.cfg.dataset.path,
                                    state_key=self.cfg.dataset.state_key,
                                    action_key=self.cfg.dataset.action_key,
                                    pred_horizon=self.cfg.policy.pred_horizon,
                                    obs_horizon=self.cfg.policy.obs_horizon,
                                    action_horizon=self.cfg.policy.action_horizon,
                                    state_mapping_for_embed=self.cfg.state_mapping_for_embed,
                                    action_mapping_for_embed=self.cfg.action_mapping_for_embed)
        
        self.dataloader = DataLoader(self.dataset,
                                    batch_size=self.cfg.dataloader.batch_size,
                                    shuffle=self.cfg.dataloader.shuffle,
                                    num_workers=self.cfg.dataloader.num_workers,
                                    pin_memory=self.cfg.dataloader.pin_memory,
                                    persistent_workers=self.cfg.dataloader.persistent_workers,
                                    prefetch_factor=self.cfg.dataloader.prefetch_factor)
        
        self.state_dim = self.dataset.state_dim
        self.action_dim = self.dataset.action_dim

        state_mapping_for_extract = self.cfg.state_mapping_for_extract
        state_mapping_for_embed = self.cfg.state_mapping_for_embed
        
        self.learner = HybridTransformerStateDiffPolicyNoiseSim(state_dim=self.state_dim,
                                                    action_dim=self.action_dim,
                                                    obs_horizon=self.cfg.policy.obs_horizon,
                                                    pred_horizon=self.cfg.policy.pred_horizon,
                                                    action_horizon=self.cfg.policy.action_horizon,
                                                    sae_hidden_mv_channels=self.cfg.policy.sae_hidden_mv_channels,
                                                    sae_in_s_channels=self.cfg.policy.sae_in_s_channels,
                                                    sae_out_s_channels=self.cfg.policy.sae_out_s_channels,
                                                    sae_hidden_s_channels=self.cfg.policy.sae_hidden_s_channels,
                                                    sae_num_blocks=self.cfg.policy.sae_num_blocks,
                                                    noise_pred_net_n_layer=self.cfg.policy.noise_pred_net_n_layer,
                                                    noise_pred_net_n_head=self.cfg.policy.noise_pred_net_n_head,
                                                    noise_pred_net_n_emb=self.cfg.policy.noise_pred_net_n_emb,
                                                    noise_pred_net_p_drop_emb=self.cfg.policy.noise_pred_net_p_drop_emb,
                                                    noise_pred_net_p_drop_attn=self.cfg.policy.noise_pred_net_p_drop_attn,
                                                    noise_pred_net_causal_attn=self.cfg.policy.noise_pred_net_causal_attn,
                                                    noise_pred_net_time_as_cond=self.cfg.policy.noise_pred_net_time_as_cond,
                                                    noise_pred_net_n_cond_layers=self.cfg.policy.noise_pred_net_n_cond_layers,
                                                    noise_scheduler_type=self.cfg.policy.noise_scheduler_type,
                                                    noise_scheduler_prediction_type=self.cfg.policy.noise_scheduler_prediction_type,
                                                    num_training_diffusion_iters=self.cfg.policy.num_training_diffusion_iters,
                                                    num_inference_diffusion_iters=self.cfg.policy.num_inference_diffusion_iters,
                                                    action_mapping_for_embed=self.cfg.action_mapping_for_embed,
                                                    state_mapping_for_embed=state_mapping_for_embed,
                                                    action_mapping_for_extract=self.cfg.action_mapping_for_extract,
                                                    last_n_percentage_of_denoising_steps_for_action_decoder=self.cfg.policy.last_n_percentage_of_denoising_steps_for_action_decoder)
        

        cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)
        cfg_dict["dimensions"] = {"state_dim": self.state_dim, "action_dim": self.action_dim}
        cfg_dict["env_args"] = self.dataset.get_env_args()
        cfg_dict["num_parameters_in_policy"] = sum(p.numel() for p in self.learner.parameters())
        self.cfg = OmegaConf.create(cfg_dict) 
        
        self.optimizer = torch.optim.AdamW(self.learner.parameters(), 
                                           lr=self.cfg.optimizer.lr,
                                           weight_decay=self.cfg.optimizer.weight_decay)
        
        self.lr_scheduler = get_scheduler(self.cfg.lr_scheduler.type,
                                         optimizer=self.optimizer,
                                         num_warmup_steps=self.cfg.lr_scheduler.num_warmup_steps,
                                         num_training_steps=len(self.dataloader) * self.cfg.num_training_epochs)
        
        # Use accelerator to prepare model, optimizer, dataloader and scheduler
        self.learner, self.optimizer, self.dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.learner, self.optimizer, self.dataloader, self.lr_scheduler
        )
        
        # Only one process should save the config
        if self.accelerator.is_main_process:
            OmegaConf.save(config=self.cfg, f=os.path.join(self.ckpt_dir, "config.yaml"))

        if torch.cuda.is_available() and hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(enabled=True)
            if self.accelerator.is_main_process:
                print("Flash Attention SDP enabled")

        

    def training_one_batch(self, batch):
        super().training_one_batch(batch)
        
        states, actions = batch

        # Cast inputs to bf16 but keep model weights as fp32
        # The accelerator will handle autocast during forward/backward passes
        states = states.to(self.device)
        actions = actions.to(self.device)

        self.optimizer.zero_grad()
        
        # Handle both wrapped and unwrapped models
        if hasattr(self.learner, 'compute_loss'):
            loss = self.learner.compute_loss((states, actions))
        else:
            # When wrapped with DDP, access via module attribute
            loss = self.learner.module.compute_loss((states, actions))

        # Use accelerator for backward pass
        self.accelerator.backward(loss)
        torch.nn.utils.clip_grad_norm_(self.learner.parameters(), self.cfg.optimizer.clip_grad_max_norm)
        self.optimizer.step()
        self.lr_scheduler.step()

        if self.accelerator.is_main_process and self.curr_step_idx % 1000 == 0:
            param_dtype = next(self.learner.parameters()).dtype
            print(f"Model parameter dtype: {param_dtype}")
            
        if self.accelerator.is_main_process and self.curr_step_idx % 100 == 0:
            grad_norms = {}
            for name, param in self.learner.named_parameters():
                if param.grad is not None:
                    grad_norms[name] = param.grad.norm().item()

            largest_grads = sorted(grad_norms.items(), key=lambda x: x[1], reverse=True)[:5]
            for name, norm in largest_grads:
                self.writer.add_scalar(f"Gradients/{name}", norm, self.curr_step_idx)

        return loss.item()
    
    def evaluation(self):
        eval_rollout_lengths = []
        is_eval_rollout_success = []
        log_imgs = None

        unwrapped_policy= self.accelerator.unwrap_model(self.learner)

        with tqdm(total=self.cfg.num_eval_rollouts, desc="Number of Evaluation Rollouts") as pbar:
            for eval_rollout_idx in range(self.cfg.num_eval_rollouts):
                eval_env = RobosuiteStateOnlyEnvWrapper(self.dataset.get_env_args())
                obs, info = eval_env.reset()

                obs_deque = collections.deque([obs] * self.cfg.policy.obs_horizon, maxlen=self.cfg.policy.obs_horizon)

                eval_step_idx = 0

                done = False
                terminated = False
                truncated = False

                if eval_rollout_idx == self.cfg.num_eval_rollouts - 1:
                    log_imgs = [eval_env.get_rendered_img()]

                with tqdm(total=self.cfg.max_num_steps_per_eval_rollout, desc="Number of Evaluation Steps") as pbar:
                    while eval_step_idx < self.cfg.max_num_steps_per_eval_rollout and not done:
                        # Extract observations properly
                        states = np.stack([x['state'] for x in obs_deque])

                        states = torch.from_numpy(states).to(torch.bfloat16)
                        
                        # Predict actions using the PGA mappings from config
                        learner_action = unwrapped_policy.predict_action(states)
                        
                        for i in range(len(learner_action)):
                            curr_action = learner_action[i].cpu().numpy()
                            curr_action = convert_to_axis_angle_action(curr_action)

                            obs, reward, terminated, truncated, info = eval_env.step(curr_action)

                            if eval_rollout_idx == self.cfg.num_eval_rollouts - 1:
                                log_imgs.append(eval_env.get_rendered_img())

                            done = terminated or truncated
                            obs_deque.append(obs)
                            eval_step_idx += 1
                            pbar.update(1)

                            is_success = eval_env.is_success()

                            if eval_step_idx > self.cfg.max_num_steps_per_eval_rollout or truncated:
                                is_eval_rollout_success.append(False)
                                done = True
                            if terminated or is_success['task']:
                                is_eval_rollout_success.append(True)
                                done = True
                            if done:
                                break
                eval_rollout_lengths.append(eval_step_idx)
                eval_env.reset()
                pbar.update(1)
        eval_env.close()
        del eval_env
        mean_eval_rollout_length = np.mean(eval_rollout_lengths)
        std_eval_rollout_length = np.std(eval_rollout_lengths)
        success_rate = np.mean(is_eval_rollout_success)

        self.writer.add_scalar("Evaluation/Mean Rollout Length(Epoch)", mean_eval_rollout_length, self.curr_epoch_idx)
        self.writer.add_scalar("Evaluation/Std Rollout Length(Epoch)", std_eval_rollout_length, self.curr_epoch_idx)
        self.writer.add_scalar("Evaluation/Success Rate(Epoch)", success_rate, self.curr_epoch_idx)

        log_imgs = np.stack(log_imgs)
        log_imgs = np.expand_dims(log_imgs, axis=0)  # Add batch dimension
        log_imgs = torch.from_numpy(log_imgs)
        log_imgs = log_imgs.permute(0, 1, 4, 2, 3)  # Rearrange dimensions to (N, T, C, H, W)

        # Reduce the resolution by 4 times for each timestep
        resized_imgs = []
        for i in range(log_imgs.shape[1]):
            resized_img = F.interpolate(log_imgs[:, i], scale_factor=0.4, mode='bilinear', align_corners=False)
            resized_imgs.append(resized_img)
        log_imgs = torch.stack(resized_imgs, dim=1)

        self.writer.add_video('Evaluation/Video(Epoch)', log_imgs, self.curr_epoch_idx)

@hydra.main(
    version_base=None,
    config_path='../config',
    config_name="hybrid_gatr_transformer_state_nsim_stack.yaml")
def main(cfg):
    trainer = HybridTransformerStateNoiseSimulationTraining(cfg)
    trainer.run()

if __name__ == "__main__":
    main()