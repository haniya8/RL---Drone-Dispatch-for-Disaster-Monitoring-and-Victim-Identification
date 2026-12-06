"""MAPPO training hyperparameters (Member 3)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class TrainConfig:
    # env
    env_config: str | None = None     # path to an EnvConfig YAML (None = default small)

    # rollout / optimization
    total_env_steps: int = 1_000_000
    rollout_steps: int = 256          # env steps collected per update
    epochs: int = 4                   # PPO epochs per update
    minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    value_clip: bool = True           # clip critic updates (in normalized-return units)
    normalize_returns: bool = True    # scale critic targets by running return mean/std

    # networks
    actor_hidden: int = 128
    critic_hidden: int = 256

    # infra
    seed: int = 0
    device: str = "auto"              # "auto" | "cpu" | "cuda"
    log_dir: str = "runs/mappo"
    log_interval: int = 1             # updates between CSV/console logs
    checkpoint_interval: int = 50     # updates between checkpoints
    eval_interval: int = 0            # updates between quick evals (0 = off)
    eval_seeds: int = 10

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "TrainConfig":
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        data.update(overrides)
        return cls(**data)

    def replace(self, **kw) -> "TrainConfig":
        return dataclasses.replace(self, **kw)
