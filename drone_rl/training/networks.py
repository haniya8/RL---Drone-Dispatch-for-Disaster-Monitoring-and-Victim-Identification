"""Actor and critic networks for MAPPO (Member 3).

The actor is **shared** across all (homogeneous) drones and reads only the
egocentric observation, so it is size- and team-size-independent (env_spec.md
section 8.4). The critic is **centralized**: it reads the global ``env.state()``
vector and is used only during training (CTDE). Member 1 guarantees both input
shapes are fixed per config.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

_NEG_INF = -1e9


def _orthogonal(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    """Shared policy: (local grid + vec) -> masked action logits."""

    def __init__(self, n_channels: int, k: int, vec_dim: int,
                 n_actions: int, hidden: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            _orthogonal(nn.Conv2d(n_channels, 32, 3, padding=1)), nn.ReLU(),
            _orthogonal(nn.Conv2d(32, 32, 3, padding=1)), nn.ReLU(),
            nn.Flatten(),
        )
        conv_out = 32 * k * k
        self.trunk = nn.Sequential(
            _orthogonal(nn.Linear(conv_out + vec_dim, hidden)), nn.ReLU(),
            _orthogonal(nn.Linear(hidden, hidden)), nn.ReLU(),
        )
        self.head = _orthogonal(nn.Linear(hidden, n_actions), gain=0.01)

    def forward(self, local: torch.Tensor, vec: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """Return action logits with invalid actions masked to -inf."""
        feats = torch.cat([self.conv(local), vec], dim=-1)
        logits = self.head(self.trunk(feats))
        return logits.masked_fill(mask < 0.5, _NEG_INF)

    def distribution(self, local, vec, mask) -> Categorical:
        return Categorical(logits=self.forward(local, vec, mask))


class Critic(nn.Module):
    """Centralized value function over the global state vector."""

    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal(nn.Linear(state_dim, hidden)), nn.ReLU(),
            _orthogonal(nn.Linear(hidden, hidden)), nn.ReLU(),
            _orthogonal(nn.Linear(hidden, 1), gain=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
