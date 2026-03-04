import torch
import torch.nn as nn

class BasePolicy(nn.Module):
    def __init__(self,
                 state_dim=9,
                 action_dim=9,
                 obs_horizon=2,
                 pred_horizon=16,
                 action_horizon=8):
        super().__init__()
        self._dummy_variable = nn.Parameter()

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon

    def forward(self, **kwargs):
        raise NotImplementedError()

    def predict_action(self, obs) -> list:
        raise NotImplementedError()

    def compute_loss(self, batch):
        raise NotImplementedError()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype