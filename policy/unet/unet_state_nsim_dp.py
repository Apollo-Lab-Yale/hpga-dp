import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from policy.base.base_policy import BasePolicy
from policy.unet.model.unet import ConditionalUnet1D

class UNetStateNoiseSimDiffusionPolicy(BasePolicy):
    def __init__(self,
                 state_dim,
                 action_dim,
                 obs_horizon,
                 pred_horizon,
                 action_horizon,
                 down_dims=[512, 256, 128],
                 diffusion_step_embed_dim=512,
                 num_diffusion_iters=100):
        super().__init__(state_dim=state_dim,
                         action_dim=action_dim,
                         obs_horizon=obs_horizon,
                         pred_horizon=pred_horizon,
                         action_horizon=action_horizon)

        self.num_diffusion_iters = num_diffusion_iters

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon'
        )

        self.noise_pred_net = ConditionalUnet1D(input_dim=action_dim,
                                                global_cond_dim=state_dim * obs_horizon,
                                                diffusion_step_embed_dim=diffusion_step_embed_dim, down_dims=down_dims)

        print("========== Diffusion Policy Info ==========")
        print("Backbone: UNet")
        print("Training Method: Noise Simulation")
        print("Input Modality: State")
        print("Number of Parameters: ", sum(p.numel() for p in self.parameters()))
        print("===========================================")
    
    def forward(self, sample, timestep, global_cond):
        noise_pred = self.noise_pred_net(sample, timestep, global_cond=global_cond)
        return noise_pred

    def predict_action(self, obs) -> list:
        B = 1

        with torch.no_grad():
            obs_cond = obs.unsqueeze(0).flatten(start_dim=1).float().cuda()

            noisy_action = torch.randn(
                (B, self.pred_horizon, self.action_dim), device=self.device)
            naction = noisy_action

            self.noise_scheduler.set_timesteps(self.num_diffusion_iters)

            for k in self.noise_scheduler.timesteps:
                noise_pred = self.forward(sample=naction,
                                          timestep=k,
                                          global_cond=obs_cond)

                naction = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=naction
                ).prev_sample

            naction = naction.detach().to('cpu').numpy()
            action_pred = naction[0]

            start = self.obs_horizon - 1
            end = start + self.action_horizon
            action = action_pred[start:end, :]

            return action

    def compute_loss(self, batch):
        states, actions = batch
        B = states.shape[0]

        obs_cond = states[:, :self.obs_horizon, :]
        obs_cond = obs_cond.flatten(start_dim=1)
        noise = torch.randn(actions.shape, device=self.device)

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device
        ).long()

        noisy_actions = self.noise_scheduler.add_noise(actions, noise, timesteps)

        noisy_actions = noisy_actions.float()
        timesteps = timesteps.float()
        obs_cond = obs_cond.float()

        noise_pred = self.forward(noisy_actions, timesteps, obs_cond)

        loss = torch.nn.functional.mse_loss(noise_pred, noise)

        return loss
