import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from policy.base.base_policy import BasePolicy
from policy.unet.model.unet import ConditionalUnet1D
from policy.utils.vision_encoder import get_resnet, replace_bn_with_gn, normalize_images


class UNetRGBNoiseSimDiffusionPolicy(BasePolicy):
    def __init__(self,
                 state_dim,
                 action_dim,
                 img_width,
                 img_height,
                 obs_horizon,
                 pred_horizon,
                 action_horizon,
                 vision_feature_dim,
                 down_dims=[512, 256, 128],
                 diffusion_step_embed_dim=512,
                 num_diffusion_iters=100):
        super().__init__(state_dim=state_dim,
                         action_dim=action_dim,
                         obs_horizon=obs_horizon,
                         pred_horizon=pred_horizon,
                         action_horizon=action_horizon)
        self.img_width = img_width
        self.img_height = img_height
        self.vision_feature_dim = vision_feature_dim

        self.num_diffusion_iters = num_diffusion_iters

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon'
        )

        vision_encoder = get_resnet('resnet18')
        self.vision_encoder = replace_bn_with_gn(vision_encoder)

        self.noise_pred_net = ConditionalUnet1D(input_dim=action_dim,
                                                global_cond_dim=(state_dim + vision_feature_dim) * obs_horizon,
                                                diffusion_step_embed_dim=diffusion_step_embed_dim, down_dims=down_dims)

        print("========== Diffusion Policy Info ==========")
        print("Backbone: UNet")
        print("Training Method: Noise Simulation")
        print("Input Modality: RGB")
        print("Number of Parameters: ", sum(p.numel() for p in self.parameters()))
        print("===========================================")

    def forward(self, sample, timestep, global_cond):
        noise_pred = self.noise_pred_net(sample, timestep, global_cond=global_cond)
        return noise_pred

    def predict_action(self, obs) -> list:
        B = 1

        images, agent_poses = obs

        images = images.to(self.device, self.dtype)
        agent_poses = agent_poses.to(self.device, self.dtype)

        nagent_poses = agent_poses

        #nimages = images.permute(0, 3, 1, 2)
        #nimages = normalize_images(images, permute=False)
        nimages = images

        nimages = nimages.float()

        #nimages = torch.from_numpy(nimages).to(self.device, dtype=torch.float32)
        #nagent_poses = torch.from_numpy(nagent_poses).to(self.device, dtype=torch.float32)

        with torch.no_grad():
            image_features = self.vision_encoder(nimages)

            obs_features = torch.cat([image_features, nagent_poses], dim=-1)

            obs_cond = obs_features.unsqueeze(0).flatten(start_dim=1)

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
        nimage, nagent_pos, naction = batch
        nimage = normalize_images(nimage)
        #nimage = nimage.permute(0, 1, 4, 2, 3)

        B = nagent_pos.shape[0]

        image_features = self.vision_encoder(nimage.flatten(end_dim=1).float())
        image_features = image_features.reshape(*nimage.shape[:2], -1)

        obs_features = torch.cat([image_features, nagent_pos], dim=-1)

        obs_cond = obs_features.flatten(start_dim=1)

        noise = torch.randn(naction.shape, device=self.device)

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=self.device
        ).long()

        noisy_actions = self.noise_scheduler.add_noise(naction, noise, timesteps)

        noisy_actions = noisy_actions.float()
        timesteps = timesteps.float()
        obs_cond = obs_cond.float()

        noise_pred = self.forward(noisy_actions, timesteps, obs_cond)

        loss = torch.nn.functional.mse_loss(noise_pred, noise)

        return loss
