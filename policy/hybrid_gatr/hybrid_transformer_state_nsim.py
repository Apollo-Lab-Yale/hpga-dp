import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time
import torch
import torch.func as func 
from torch import nn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler 
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler
from gatr import GATr, SelfAttentionConfig, MLPConfig
from gatr.interface import (embed_point,
                            extract_point,
                            embed_scalar, 
                            extract_scalar, 
                            embed_rotation,
                            embed_translation)
from policy.base.base_policy import BasePolicy
from policy.utils.positional_embedding import SinusoidalPosEmb
from policy.utils.pga_utils import PGAEmbedding, embed_data_in_pga, extract_data_from_pga, get_num_mv_channels_from_mapping
from policy.transformer.model.transformer import TransformerForDiffusion
from policy.utils.mask_generator import LowdimMaskGenerator
from einops import rearrange, reduce

class HybridTransformerStateDiffPolicyNoiseSim(BasePolicy):
    def __init__(self,
                 state_dim,
                 action_dim,
                 obs_horizon,
                 pred_horizon,
                 action_horizon,
                 sae_hidden_mv_channels,
                 sae_in_s_channels,
                 sae_out_s_channels,
                 sae_hidden_s_channels,
                 sae_num_blocks,
                 noise_pred_net_n_layer,
                 noise_pred_net_n_head,
                 noise_pred_net_n_emb,
                 noise_pred_net_p_drop_emb,
                 noise_pred_net_p_drop_attn,
                 noise_pred_net_causal_attn,
                 noise_pred_net_time_as_cond,
                 noise_pred_net_n_cond_layers,
                 noise_scheduler_type,
                 state_mapping_for_embed,
                 action_mapping_for_embed,
                 action_mapping_for_extract,
                 noise_scheduler_prediction_type='epsilon',
                 num_training_diffusion_iters=100,
                 num_inference_diffusion_iters=100,
                 last_n_percentage_of_denoising_steps_for_action_decoder=0.25):
        super().__init__(state_dim=state_dim,
                         action_dim=action_dim,
                         obs_horizon=obs_horizon,
                         pred_horizon=pred_horizon,
                         action_horizon=action_horizon)
        
        
        self.num_training_diffusion_iters = num_training_diffusion_iters
        self.num_inference_diffusion_iters = num_inference_diffusion_iters

        self.last_n_percentage_of_denoising_steps_for_action_decoder = last_n_percentage_of_denoising_steps_for_action_decoder

        self.state_mapping_for_embed = state_mapping_for_embed
        self.action_mapping_for_embed = action_mapping_for_embed
        self.action_mapping_for_extract = action_mapping_for_extract

        self.num_state_elements_before_embed = sum(len(item['indices']) for item in state_mapping_for_embed)
        self.num_action_elements_before_embed = sum(len(item['indices']) for item in action_mapping_for_embed) 

        quat_indices = []
        non_quat_indices = []
        for item in self.action_mapping_for_embed:
            if item['type'] == 'PGAEmbedding.ROTATION':
                quat_indices += item['indices']
            else:
                non_quat_indices += item['indices']
        self.quat_indices = quat_indices
        self.non_quat_indices = non_quat_indices
        
        self.noise_scheduler_type = noise_scheduler_type

        self.num_action_mv = get_num_mv_channels_from_mapping(action_mapping_for_embed)
        self.num_state_mv = get_num_mv_channels_from_mapping(state_mapping_for_embed)

        self.pred_obs_horizon_factor = int(pred_horizon / obs_horizon)

        if self.pred_obs_horizon_factor % 1 != 0:
            raise ValueError("Prediction horizon must be a multiple of observation horizon")

        self.noise_pred_net = TransformerForDiffusion(
            input_dim=self.num_action_elements_before_embed,
            output_dim=self.num_action_elements_before_embed,
            horizon=pred_horizon,
            n_obs_steps=obs_horizon,
            cond_dim=16 * self.num_state_mv,
            n_layer=noise_pred_net_n_layer,
            n_head=noise_pred_net_n_head,
            n_emb=noise_pred_net_n_emb,
            p_drop_emb=noise_pred_net_p_drop_emb,
            p_drop_attn=noise_pred_net_p_drop_attn,
            causal_attn=noise_pred_net_causal_attn,
            time_as_cond=noise_pred_net_time_as_cond,
            obs_as_cond=True,
            n_cond_layers=noise_pred_net_n_cond_layers,
        )

        self.mask_generator = LowdimMaskGenerator(
            action_dim=self.num_action_elements_before_embed,
            obs_dim=0,
            max_n_obs_steps=obs_horizon,
            fix_obs_steps=True,
            action_visible=False
        )

        self.state_encoder = GATr(
            in_mv_channels=self.num_state_mv,
            out_mv_channels=self.num_state_mv,
            hidden_mv_channels=sae_hidden_mv_channels,
            in_s_channels=sae_in_s_channels,
            out_s_channels=sae_out_s_channels,
            hidden_s_channels=sae_hidden_s_channels,
            num_blocks=sae_num_blocks,
            attention=SelfAttentionConfig(), 
            mlp=MLPConfig(),
        )

        self.action_decoder = GATr(
            in_mv_channels=self.num_action_mv,
            out_mv_channels=self.num_action_mv,
            hidden_mv_channels=sae_hidden_mv_channels,
            in_s_channels=sae_in_s_channels,
            out_s_channels=sae_out_s_channels,
            hidden_s_channels=sae_hidden_s_channels,
            num_blocks=sae_num_blocks,
            attention=SelfAttentionConfig(), 
            mlp=MLPConfig(),
        )


        if noise_scheduler_type == 'DDPM':
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=num_training_diffusion_iters,
                beta_schedule='squaredcos_cap_v2',
                clip_sample=True,
                prediction_type=noise_scheduler_prediction_type,
            )
        elif noise_scheduler_type == 'DDIM':
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=num_training_diffusion_iters,
                beta_schedule='squaredcos_cap_v2',
                clip_sample=True,
                prediction_type=noise_scheduler_prediction_type,
            )
        elif noise_scheduler_type == 'DPM':
            self.noise_scheduler = DPMSolverMultistepScheduler(
                num_train_timesteps=num_training_diffusion_iters,
                beta_schedule='linear',
                prediction_type=noise_scheduler_prediction_type,
                solver_order=2,
                algorithm_type="dpmsolver++", 
               solver_type="midpoint" 
            )

        print("========== Diffusion Policy Info ==========")
        print("Backbone: Hybrid")
        print("Training Method: Noise Simulation")
        print("Input Modality: State")
        print("Total Number of Parameters: ", sum(p.numel() for p in self.parameters()))
        print("Number of Parameters in Noise Prediction Network: ", sum(p.numel() for p in self.noise_pred_net.parameters()))
        print("Number of Parameters in State Encoder: ", sum(p.numel() for p in self.state_encoder.parameters()))
        print("Number of Parameters in Action Decoder: ", sum(p.numel() for p in self.action_decoder.parameters()))
        print("===========================================")

        self.start_check_for_nans = False

    def forward(self, sample, timestep, global_cond):
        return self.noise_pred_net(sample, timestep, global_cond)
    
    def conditional_sample(self,
            condition_data, condition_mask,
            cond=None
            ):
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device)

        self.noise_scheduler.set_timesteps(self.num_inference_diffusion_iters)

        for t in self.noise_scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = self.noise_pred_net(trajectory, t, cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = self.noise_scheduler.step(
                model_output, t, trajectory,
            ).prev_sample

        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory
    
    def predict_action(self, 
                       obs) -> list:
        B = 1

        Do = 3
        To = self.obs_horizon

        T = self.pred_horizon
        Da = self.num_action_elements_before_embed

        if len(obs.shape) == 2:
            obs = obs.unsqueeze(0).to(device=self.device)
        else:
            obs = obs.to(device=self.device)
        
        with torch.no_grad():
            # Use autocast for mixed precision inference
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                if self.state_mapping_for_embed is not None:
                    obs_cond = embed_data_in_pga(obs, self.state_mapping_for_embed)
                else:
                    print("State mapping is not provided. Please ensure the input is already in PGA.")
                
                obs_cond, _ = self.state_encoder(obs_cond)

                obs_cond = rearrange(obs_cond, 'b h m d -> b h (m d)')
                
                device = self.device
                dtype = self.dtype

                cond = None
                cond_data = None
                cond_mask = None
                # Pass obs as cond
                cond = obs_cond[:, :To, :]
                #print("shape of cond: ", cond.shape)
                #print("shape of obs_cond: ", obs_cond.shape)
                #cond = cond.unsqueeze(0).expand(B, To, Do)
                shape = (B, T, Da)

                cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
                cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

                nsample = self.conditional_sample(
                    cond_data,
                    cond_mask,
                    cond=cond)
                
                #print("type of nsample: ", nsample.dtype)
                nsample = embed_data_in_pga(nsample, self.action_mapping_for_embed)
                nsample, _ = self.action_decoder(nsample)
                nsample = extract_data_from_pga(nsample, self.action_mapping_for_extract)
                
                naction = nsample.float().detach()
                action_pred = naction[0]

                start = self.obs_horizon - 1
                end = start + self.action_horizon
                action = action_pred[start:end, :]

                return action

    def compute_loss(self, batch):
        obs, action = batch

        action = extract_data_from_pga(action, self.action_mapping_for_extract)

        B = obs.shape[0]

        obs, _ = self.state_encoder(obs)

        obs = obs.squeeze(2)

        cond = None
        trajectory = action

        # Handle obs as cond
        cond = obs[:, :self.obs_horizon, :]

        #print("trajectory shape: ", trajectory.shape)

        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (bsz,), device=trajectory.device
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)

        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = trajectory[condition_mask]

        #print("shape of noisy_trajectory for compute loss: ", noisy_trajectory.shape)
        #print("shape of trajectory for compute loss: ", trajectory.shape)
        #print("shape of condition_mask for compute loss: ", condition_mask.shape)
        #print("shape of cond for compute loss: ", cond.shape)

        # Predict the noise residual
        # combine the last two dim of cond
        cond = rearrange(cond, 'b h m d -> b h (m d)')
        pred = self.noise_pred_net(noisy_trajectory, timesteps, cond)

        # Partition noise_pred and noise based on timesteps
        last_n_timestep = int(self.noise_scheduler.config.num_train_timesteps * self.last_n_percentage_of_denoising_steps_for_action_decoder)
        max_step_mask = (timesteps >= (self.noise_scheduler.config.num_train_timesteps - last_n_timestep)).float().bool()

        other_step_mask = ~max_step_mask

        total_loss = 0.0
        total_samples = B

        #target = noise
        #loss = torch.nn.functional.mse_loss(pred, target, reduction='none')
        #loss = loss * loss_mask.type(loss.dtype)
        #loss = reduce(loss, 'b ... -> b (...)', 'mean')
        #loss = loss.mean()

        noise_pred = pred

        # Calculate loss separately based on the partitions
        total_loss = 0.0
        total_samples = B  # Total number of samples for normalization
        
        # For max timestep samples, use action decoder
        if max_step_mask.any():
            # Extract the samples with max timestep
            max_step_noise_pred = noise_pred[max_step_mask]
            max_step_noise = noise[max_step_mask]
            
            # Apply the action decoder flow
            max_step_noise_pred = embed_data_in_pga(max_step_noise_pred, self.action_mapping_for_embed)
            max_step_noise_pred, _ = self.action_decoder(max_step_noise_pred)
            max_step_noise_pred = extract_data_from_pga(max_step_noise_pred, self.action_mapping_for_extract)
            
            # Compute loss for max timestep samples
            max_step_loss = torch.nn.functional.mse_loss(max_step_noise_pred, max_step_noise)
            num_max_step = max_step_mask.sum().item()
            total_loss += max_step_loss * (num_max_step / total_samples)
        
        # For other timestep samples, compute MSE directly
        if other_step_mask.any():
            other_step_noise_pred = noise_pred[other_step_mask]
            other_step_noise = noise[other_step_mask]
            
            # Compute loss directly
            other_step_loss = torch.nn.functional.mse_loss(other_step_noise_pred, other_step_noise)
            num_other_step = other_step_mask.sum().item()
            total_loss += other_step_loss * (num_other_step / total_samples)

        return total_loss
    
    def check_for_nans(self, tensor, name, location):
        """Check if tensor contains NaNs and print debug info"""
        if self.start_check_for_nans:
            if torch.isnan(tensor).any():
                print(f"===== NaN detected in {name} at {location} =====")
                print(f"Shape: {tensor.shape}")
                print(f"NaN count: {torch.isnan(tensor).sum().item()}/{tensor.numel()}")
                print(f"Max value: {torch.max(torch.abs(tensor[~torch.isnan(tensor)])) if (~torch.isnan(tensor)).any() else 'All NaN'}")
                print("============================================")
                return True
            return False