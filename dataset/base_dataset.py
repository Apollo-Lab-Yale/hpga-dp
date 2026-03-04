import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import numpy as np
import h5py

from torch.utils.data import Dataset, DataLoader
import torch
import json


class BaseDataset(Dataset):
    def __init__(self,
                 dataset_path: str):
        super().__init__()

        self.dataset_path = dataset_path

        self.curr_sample_idx = 0
        self.curr_rollout_ds = None

        self.loaders = []
        self.episode_ends = np.array([0])

        self.curr_rollout_idx = 0

        has_horizons = (hasattr(self, 'obs_horizon') and 
                   hasattr(self, 'pred_horizon') and 
                   hasattr(self, 'action_horizon'))
    
        if has_horizons:
            self.try_loading_collected_rollouts(dataset_path)


    def __len__(self):
        return 1

    def __getitem__(self, idx):
        raise NotImplementedError()

    def try_loading_collected_rollouts(self, dataset_path):
        if Path(dataset_path).exists():
            self.h5f = h5py.File(dataset_path, "r")

            self.data_group = self.h5f["data"]

            env_args = self.get_env_args()
            self.env_name = env_args["env_name"]

            self.demo_keys = sorted([k for k in self.data_group.keys() if k.startswith("demo_")],
                                key=lambda x: int(x.split("_")[-1]))
            
            self.loaders = [self.data_group[k] for k in self.demo_keys]

            episode_ends_separated = np.array([len(loader["actions"]) for loader in self.loaders])

            self.episode_ends = np.cumsum(episode_ends_separated)
            self.episode_ends_offset_by_pred_horizon = self.episode_ends - self.pred_horizon

            self.episode_begins = np.concatenate(([0], self.episode_ends[:-1]))
            self.episode_begins_offset_by_obs_horizon = self.episode_begins + self.obs_horizon - 1
        
        else:
            print("====================================")
            print("No existing rollouts found in directory: ", dataset_path)
            print("====================================")

    def get_env_args(self):
        if "env_args" in self.data_group.attrs:
            env_args_json = self.data_group.attrs["env_args"]
            return json.loads(env_args_json)
        else:
            raise KeyError("The 'env_args' attribute is not found in the dataset.")


