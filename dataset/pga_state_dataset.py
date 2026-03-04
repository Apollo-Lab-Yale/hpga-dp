import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)


from pathlib import Path
import numpy as np
import h5py
import json

from torch.utils.data import Dataset, DataLoader
import torch
from dataset.state_dataset import StateDataset

from policy.utils.pga_utils import embed_data_in_pga

import sys
sys.path.insert(0, project_root)
from utils.robosuite_utils import convert_to_quaternion_action


class PGAStateDataset(StateDataset):
    def __init__(self,
                 dataset_path: str,
                 state_key: str,
                 action_key: str,
                 pred_horizon: int = 16,
                 obs_horizon: int = 2,
                 action_horizon: int = 8,
                 state_mapping_for_embed=None,
                 action_mapping_for_embed=None):

        super().__init__(dataset_path=dataset_path,
                         state_key=state_key,
                         action_key=action_key,
                         pred_horizon=pred_horizon,
                         obs_horizon=obs_horizon,
                         action_horizon=action_horizon)
        
        self.state_mapping_for_embed = state_mapping_for_embed
        self.action_mapping_for_embed = action_mapping_for_embed

    def __getitem__(self, idx):
        sampled_system_states, sampled_actions =  super().__getitem__(idx)

        sampled_actions = convert_to_quaternion_action(sampled_actions)

        sampled_system_states = embed_data_in_pga(sampled_system_states, self.state_mapping_for_embed)
        sampled_actions = embed_data_in_pga(sampled_actions, self.action_mapping_for_embed)

        return sampled_system_states, sampled_actions



   