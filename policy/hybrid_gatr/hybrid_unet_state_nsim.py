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
from policy.utils.pga_utils import PGAEmbedding, embed_data_in_pga, extract_data_from_pga, get_num_mv_channels_from_mapping, geometric_loss, masked_pga_mse_loss
from policy.transformer.model.transformer import TransformerForDiffusion
from policy.utils.mask_generator import LowdimMaskGenerator
from einops import rearrange, reduce
from policy.unet.model.unet import ConditionalUnet1D

class HybridUNetStateDiffPolicyNoiseSim(BasePolicy):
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
                 down_dims,
                 diffusion_step_embed_dim,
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

        self.num_elem_action_after_extract = sum(len(item['indices']) for item in action_mapping_for_embed)

        self.pred_obs_horizon_factor = int(pred_horizon / obs_horizon)

        if self.pred_obs_horizon_factor % 1 != 0:
            raise ValueError("Prediction horizon must be a multiple of observation horizon")

        self.noise_pred_net = ConditionalUnet1D(input_dim=self.num_action_elements_before_embed,
                                                global_cond_dim=16 * obs_horizon * self.num_state_mv,
                                                diffusion_step_embed_dim=diffusion_step_embed_dim, down_dims=down_dims)

        self.mask_generator = LowdimMaskGenerator(
            action_dim=16,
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
        noise_pred = self.noise_pred_net(sample, timestep, global_cond=global_cond)
        return noise_pred

    
    def predict_action(self, 
                       obs) -> list:
        B = 1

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
                
                #obs_cond = extract_point(obs_cond)
                obs_cond = obs_cond.squeeze(2)

                obs_cond = obs_cond.flatten(start_dim=1)

                device = self.device
                dtype = self.dtype

                noisy_action = torch.randn(
                    (B, self.pred_horizon, self.num_action_elements_before_embed), device=self.device)
                naction = noisy_action

                self.noise_scheduler.set_timesteps(self.num_inference_diffusion_iters)

                for k in self.noise_scheduler.timesteps:
                    noise_pred = self.forward(sample=naction,
                                            timestep=k,
                                            global_cond=obs_cond)

                    naction = self.noise_scheduler.step(
                        model_output=noise_pred,
                        timestep=k,
                        sample=naction
                    ).prev_sample

                naction = embed_data_in_pga(naction, self.action_mapping_for_embed)
                naction, _ = self.action_decoder(naction)
                naction = extract_data_from_pga(naction, self.action_mapping_for_extract)
                
                naction = naction.float().detach()
                action_pred = naction[0]

                start = self.obs_horizon - 1
                end = start + self.action_horizon

                action = action_pred[start:end, :]

                #if self.action_mapping_for_extract is not None:
                #    action = extract_data_from_pga(action, self.action_mapping_for_extract)
                #else:
                #    print("Action mapping is not provided. Please ensure the output can be converted from PGA.")

                return action

    def compute_loss(self, batch):
        obs, action = batch

        action = extract_data_from_pga(action, self.action_mapping_for_extract)

        B = obs.shape[0]

        obs, _ = self.state_encoder(obs)

        noise = torch.randn((B, self.pred_horizon, self.num_elem_action_after_extract), device=self.device)

        #noise = embed_data_in_pga(noise_before_embed, self.action_mapping_for_embed)

        obs = obs.squeeze(2)
        
        obs_cond = obs[:, :self.obs_horizon, :]

        obs_cond = obs_cond.flatten(start_dim=1)

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device
        ).long()

        noisy_actions = self.noise_scheduler.add_noise(action, noise, timesteps)

        noisy_actions = noisy_actions.float()
        timesteps = timesteps.float()
        obs_cond = obs_cond.float()

        noise_pred = self.forward(noisy_actions, timesteps, obs_cond)

        # Partition noise_pred and noise based on timesteps
        last_n_timestep = int(self.noise_scheduler.config.num_train_timesteps * self.last_n_percentage_of_denoising_steps_for_action_decoder)
        max_step_mask = (timesteps >= (self.noise_scheduler.config.num_train_timesteps - last_n_timestep)).float().bool()

        other_step_mask = ~max_step_mask
        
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