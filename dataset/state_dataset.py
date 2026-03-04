import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import numpy as np
import h5py
import json

from torch.utils.data import Dataset, DataLoader
import torch
from dataset.base_dataset import BaseDataset


class StateDataset(BaseDataset):
    def __init__(self,
                 dataset_path: str,
                 state_key: str,
                 action_key: str,
                 pred_horizon: int = 16,
                 obs_horizon: int = 2,
                 action_horizon: int = 8):

        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon

        self.episode_ends_offset_by_pred_horizon = None
        self.episode_begins = None
        self.episode_begins_offset_by_obs_horizon = None

        self.state_key = state_key
        self.action_key = action_key

        super().__init__(dataset_path=dataset_path)

        print("len(self.loaders): ", len(self.loaders))

        random_file_idx_for_sample_state_action_dim = np.random.randint(0, len(self.loaders))

        if self.state_key not in self.loaders[random_file_idx_for_sample_state_action_dim]:
            raise ValueError(f"State key {self.state_key} not found in the dataset")
        if self.action_key not in self.loaders[random_file_idx_for_sample_state_action_dim]:
            raise ValueError(f"Action key {self.action_key} not found in the dataset")
        
        sampled_state_for_dim = self.concat_obs(self.loaders[random_file_idx_for_sample_state_action_dim])
        sampled_action_for_dim = self.loaders[random_file_idx_for_sample_state_action_dim][self.action_key]

        self.state_dim = sampled_state_for_dim.shape[-1]
        self.action_dim = sampled_action_for_dim.shape[-1]

    def __len__(self):
        return self.episode_ends[-1] - 1
        
    def check_if_idx_at_end_of_episode(self, idx, file_idx):
        curr_episode_end_offset_by_pred_horizon = self.episode_ends_offset_by_pred_horizon[file_idx]
        is_end_of_episode = idx >= curr_episode_end_offset_by_pred_horizon
        num_steps_remaining = self.episode_ends[file_idx] - idx
        return is_end_of_episode, num_steps_remaining

    def check_if_idx_at_beginning_of_episode(self, idx, file_idx):
        curr_episode_begin_offset_by_obs_horizon = self.episode_begins_offset_by_obs_horizon[file_idx]
        is_beginning_of_episode = idx < curr_episode_begin_offset_by_obs_horizon
        num_steps_remaining = curr_episode_begin_offset_by_obs_horizon - idx
        return is_beginning_of_episode, num_steps_remaining
    
    def concat_obs(self, group):
        # Create a list to hold flattened observation data
            obs_key_concat_seq = [
                'robot0_eef_pos',
                'robot0_eef_quat',
                'robot0_gripper_qpos',
                'robot0_gripper_qvel',
                'object'
            ]
            
            # Initialize an empty list to store observation arrays
            obs_data = []
            
            # Get all timesteps at once for each observation key
            for key in obs_key_concat_seq:
                if key in group["obs"]:
                    # Get the data for this observation key
                    obs_component = np.array(group["obs"][key][()])
                    # Flatten each observation to be a 2D array [timesteps, features]
                    if len(obs_component.shape) > 2:
                        obs_component = obs_component.reshape(obs_component.shape[0], -1)
                    
                    # =========== PROCCESS OBJECCT OBSERVATION BASED ON ENV_NAME ==============
                    if key == "object":
                        if self.env_name == "Coffee_D0" or self.env_name == "MugCleanup_D0" or self.env_name == "Threading_D0":
                            # Batched version for Coffee_D0
                            coffee_pod_pos = obs_component[:, 0:3]
                            
                            coffee_pod_quat_xyzw = obs_component[:, 3:7]
                            coffee_pod_quat = np.zeros((obs_component.shape[0], 4))
                            coffee_pod_quat[:, 0] = coffee_pod_quat_xyzw[:, 3]  # w
                            coffee_pod_quat[:, 1] = coffee_pod_quat_xyzw[:, 0]  # x
                            coffee_pod_quat[:, 2] = coffee_pod_quat_xyzw[:, 1]  # y
                            coffee_pod_quat[:, 3] = coffee_pod_quat_xyzw[:, 2]  # z
                            
                            coffee_machine_pos = obs_component[:, 14:17]
                            
                            coffee_machine_quat_xyzw = obs_component[:, 7:11]
                            coffee_machine_quat = np.zeros((obs_component.shape[0], 4))
                            coffee_machine_quat[:, 0] = coffee_machine_quat_xyzw[:, 3]  # w
                            coffee_machine_quat[:, 1] = coffee_machine_quat_xyzw[:, 0]  # x
                            coffee_machine_quat[:, 2] = coffee_machine_quat_xyzw[:, 1]  # y
                            coffee_machine_quat[:, 3] = coffee_machine_quat_xyzw[:, 2]  # z
                            
                            needed_part = np.concatenate(
                                [coffee_pod_pos, coffee_pod_quat, coffee_machine_pos, coffee_machine_quat], 
                                axis=1
                            )

                            obs_data.append(needed_part)
                        elif self.env_name == "Stack_D0":
                            # Batched version for Stack_D0
                            cube_a_pos = obs_component[:, 0:3]
                            
                            cube_a_quat_xyzw = obs_component[:, 3:7]
                            cube_a_quat = np.zeros((obs_component.shape[0], 4))
                            cube_a_quat[:, 0] = cube_a_quat_xyzw[:, 3]  # w
                            cube_a_quat[:, 1] = cube_a_quat_xyzw[:, 0]  # x
                            cube_a_quat[:, 2] = cube_a_quat_xyzw[:, 1]  # y
                            cube_a_quat[:, 3] = cube_a_quat_xyzw[:, 2]  # z
                            
                            cube_b_pos = obs_component[:, 7:10]
                            
                            cube_b_quat_xyzw = obs_component[:, 10:14]
                            cube_b_quat = np.zeros((obs_component.shape[0], 4))
                            cube_b_quat[:, 0] = cube_b_quat_xyzw[:, 3]  # w
                            cube_b_quat[:, 1] = cube_b_quat_xyzw[:, 0]  # x
                            cube_b_quat[:, 2] = cube_b_quat_xyzw[:, 1]  # y
                            cube_b_quat[:, 3] = cube_b_quat_xyzw[:, 2]  # z

                            needed_part = np.concatenate(
                                [cube_a_pos, cube_a_quat, cube_b_pos, cube_b_quat],
                                axis=1
                            )
                            
                            obs_data.append(needed_part)
                        elif self.env_name == "Square_D0":
                            needed_part = obs_component[:, 7:]
                            # 3-7 is quaternion in (x,y,z,w) format
                            # convert to (w,x,y,z) format
                            quat = np.zeros((needed_part.shape[0], 4))
                            quat[:, 0] = needed_part[:, 6]
                            quat[:, 1] = needed_part[:, 3]
                            quat[:, 2] = needed_part[:, 4]
                            quat[:, 3] = needed_part[:, 5]
                            needed_part[:, 3:7] = quat
                            obs_data.append(needed_part)
                    # =========================================================================
                    else:
                        obs_data.append(obs_component)
            
            # Concatenate all observation components along axis 1 (feature dimension)
            return np.concatenate(obs_data, axis=1)

    def __getitem__(self, idx):
        file_idx = self.episode_ends.searchsorted(idx, side='right')
        group = self.loaders[file_idx]

        is_end_of_episode, num_steps_remaining_to_end = self.check_if_idx_at_end_of_episode(idx, file_idx)
        is_beginning_of_episode, num_steps_remaining_to_start = self.check_if_idx_at_beginning_of_episode(idx, file_idx)

        processed_idx = idx - (self.episode_ends[file_idx - 1] if file_idx > 0 else 0)

        # Access the states and actions correctly from the HDF5 structure
        # For state_key, if it's 'obs', we need to handle it differently as it's a group
        if self.state_key == 'obs':
            states_ds = self.concat_obs(group)
        else:
            # If it's not 'obs', we can access it directly
            states_ds = np.array(group[self.state_key][()])
        
        # Actions are accessed directly
        actions_ds = np.array(group[self.action_key][()])

        if not is_beginning_of_episode and not is_end_of_episode:
            sampled_system_states = states_ds[processed_idx - self.obs_horizon + 1 : processed_idx + 1]
            sampled_actions = actions_ds[processed_idx : processed_idx + self.pred_horizon]

        elif is_beginning_of_episode and not is_end_of_episode:
            num_samples_we_have = self.obs_horizon - num_steps_remaining_to_start

            sampled_system_states = np.concatenate(
                [
                    np.tile(states_ds[0:1], (num_steps_remaining_to_start, 1)),
                    states_ds[:num_samples_we_have]
                ],
                axis=0
            )

            sampled_actions = actions_ds[processed_idx : processed_idx + self.pred_horizon]

        elif not is_beginning_of_episode and is_end_of_episode:
            num_action_samples_to_pad = self.pred_horizon - num_steps_remaining_to_end

            sampled_system_states = states_ds[processed_idx - self.obs_horizon + 1 : processed_idx + 1]
            sampled_actions = np.concatenate(
                [
                    actions_ds[processed_idx : processed_idx + num_steps_remaining_to_end],
                    np.tile(actions_ds[-1:], (num_action_samples_to_pad, 1))
                ],
                axis=0
            )


        else:
            print("====================================")
            print("Encounter error for index: ", idx)
            print("Printing out relevant information for debugging")
            print("File index: ", file_idx)
            print("Searchsorted value in episode ends: ", self.episode_ends.searchsorted(idx, side='right'))
            print("Corresponding value in episode ends: ", self.episode_ends[file_idx])
            print("Processed index: ", processed_idx)
            print("Is beginning of episode: ", is_beginning_of_episode)
            print("Is end of episode: ", is_end_of_episode)
            print("Number of steps remaining to start: ", num_steps_remaining_to_start)
            print("Number of steps remaining to end: ", num_steps_remaining_to_end)
            print("====================================")
            raise Exception(
                f'Error: Index {idx} is at the beginning of the episode ({is_beginning_of_episode}), and at the end of the episode ({is_end_of_episode})')

        return sampled_system_states, sampled_actions

    def close(self):
        if self.h5f is not None:
            self.h5f.close()
            self.h5f = None


# test
if __name__ == "__main__":
    dataset_path = 'docker/dependencies/robomimic/datasets/lift/ph/low_dim_v15.hdf5'
    state_key = 'obs'
    action_key = 'actions'
    
    state_dataset = StateDataset(dataset_path=dataset_path, state_key=state_key, action_key=action_key)
    print(f"Dataset size: {len(state_dataset)}")
    
    prev_state_dim = None
    prev_action_dim = None
    
    print("\n=== Testing Individual Samples ===")

    for idx in range(5):
        sampled_system_states, sampled_actions = state_dataset[idx]
    
        if prev_state_dim is None:
            prev_state_dim = sampled_system_states.shape
        else:
            assert prev_state_dim == sampled_system_states.shape, f"State dim not consistent at index {idx}. Expected {prev_state_dim}, got {sampled_system_states.shape}"
    
        if prev_action_dim is None:
            prev_action_dim = sampled_actions.shape
        else:
            assert prev_action_dim == sampled_actions.shape, f"Action dim not consistent at index {idx}. Expected {prev_action_dim}, got {sampled_actions.shape}"
    
        print(f"Sample {idx} - State dim: {sampled_system_states.shape}, Action dim: {sampled_actions.shape}")
    
    print("\nState dim: ", prev_state_dim)
    print("Action dim: ", prev_action_dim)

    print("Max in state: ", np.max(sampled_system_states))
    print("Min in state: ", np.min(sampled_system_states))
    
    print("\n=== Testing Batch Processing ===")
    batch_size = 256
    data_loader = DataLoader(
        state_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False
    )
    
    for epoch in range(5):
        print(f"\nEpoch {epoch+1}")
        batch_count = 0
        
        for batch_idx, (states, actions) in enumerate(data_loader):
            batch_count += 1
            if batch_idx < 2:  
                print(f"  Batch {batch_idx+1}: States shape: {states.shape}, Actions shape: {actions.shape}")
            
            if not isinstance(states, torch.Tensor):
                states = torch.from_numpy(states).float()
            if not isinstance(actions, torch.Tensor):
                actions = torch.from_numpy(actions).float()
            
            if batch_idx >= 9:
                print(f"  ... showing only first 10 of {len(data_loader)} batches")
                break
                
        print(f" Processed {batch_count} batches in epoch {epoch+1}")