import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
import torch
import random
import numpy as np
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset.base_dataset import BaseDataset
from policy.base.base_policy import BasePolicy
from omegaconf import OmegaConf
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils.dataclasses import DDPCommunicationHookType

class BaseTraining:
    def __init__(self, cfg):
        self.cfg = cfg

        # Initialize accelerator for distributed training
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            kwargs_handlers=[ddp_kwargs], 
            mixed_precision='bf16',
            gradient_accumulation_steps=1,
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.log_dir = f"logs/{self.cfg.training_session_name}"
        self.ckpt_dir = f"ckpts/{self.cfg.training_session_name}"

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self.writer = SummaryWriter(self.log_dir)

        seed = self.cfg.random_seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.dataset = BaseDataset(dataset_path=self.cfg.dataset.path)

        self.dataloader = DataLoader(self.dataset,
                                    batch_size=self.cfg.dataloader.batch_size,
                                    shuffle=self.cfg.dataloader.shuffle,
                                    num_workers=self.cfg.dataloader.num_workers)

        self.learner = BasePolicy()

        self.curr_epoch_idx = 0

        self.curr_step_idx = 0


    def training_one_batch(self, batch):
        self.curr_step_idx += 1
        return 0

    def evaluation(self):
        raise NotImplementedError()

    def run(self):
        if self.accelerator.is_main_process:
            config_str = OmegaConf.to_yaml(self.cfg)
            self.writer.add_text("Config", config_str)

        with tqdm(range(self.cfg.num_training_epochs), desc="Training Epochs", disable=not self.accelerator.is_main_process) as pbar:
            for curr_epoch_idx in pbar:

                self.curr_epoch_idx = curr_epoch_idx

                losses = []

                for batch_idx, batch in enumerate(tqdm(self.dataloader, desc="Batch Progress", disable=not self.accelerator.is_main_process)):
                    loss = self.training_one_batch(batch)
                    if self.accelerator.is_main_process:
                        self.writer.add_scalar("Training/Batch Loss", loss, curr_epoch_idx * len(self.dataloader) + batch_idx)
                    losses.append(loss)
                
                # Gather losses from all processes
                all_losses = self.accelerator.gather(torch.tensor(losses, device=self.accelerator.device)).cpu().numpy()
                mean_loss = np.mean(all_losses)
                
                if self.accelerator.is_main_process:
                    self.writer.add_scalar("Training/Epoch Loss", mean_loss, curr_epoch_idx)

                    if self.cfg.use_eval and (curr_epoch_idx % self.cfg.eval_and_save_every_n_epochs == 0) and (curr_epoch_idx != 0):
                        # For evaluation, use unwrapped model
                        unwrapped_model = self.accelerator.unwrap_model(self.learner)
                        self.evaluation()
                        unwrapped_model.save(path=f"{self.ckpt_dir}/{self.curr_epoch_idx}.ckpt")
                
                # Make sure all processes wait for the main process to finish evaluation
                self.accelerator.wait_for_everyone()