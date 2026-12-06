"""Wrap a trained MAPPO actor as a Member 4 :class:`Policy` (Member 3).

This is the integration seam: the learned actor implements the same
``act(observations) -> {agent: int}`` interface the baselines use, so the whole
``drone_rl.eval`` harness (metrics, runner, plots, replay) evaluates the trained
agent with no changes.
"""
from __future__ import annotations

import numpy as np
import torch

from drone_rl.baselines.base import Policy
from drone_rl.training.mappo import resolve_device
from drone_rl.training.networks import Actor


class MappoPolicy(Policy):
    name = "mappo"

    def __init__(self, actor: Actor, device, deterministic: bool = True):
        self.actor = actor.to(device).eval()
        self.device = device
        self.deterministic = deterministic

    @classmethod
    def from_checkpoint(cls, path: str, env, device: str = "auto",
                        deterministic: bool = True) -> "MappoPolicy":
        dev = resolve_device(device)
        a0 = env.possible_agents[0]
        space = env.observation_space(a0)
        c, k, _ = space["local"].shape
        vec_dim = space["vec"].shape[0]
        n_actions = env.action_space(a0).n
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        hidden = int(ckpt.get("tcfg", {}).get("actor_hidden", 128))
        actor = Actor(c, k, vec_dim, n_actions, hidden)
        actor.load_state_dict(ckpt["actor"])
        return cls(actor, dev, deterministic)

    @torch.no_grad()
    def act(self, observations: dict) -> dict:
        agents = list(observations)
        local = torch.as_tensor(
            np.stack([observations[a]["local"] for a in agents]),
            dtype=torch.float32, device=self.device)
        vec = torch.as_tensor(
            np.stack([observations[a]["vec"] for a in agents]),
            dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(
            np.stack([np.asarray(observations[a]["action_mask"]) for a in agents]),
            dtype=torch.float32, device=self.device)
        dist = self.actor.distribution(local, vec, mask)
        action = dist.probs.argmax(-1) if self.deterministic else dist.sample()
        return {a: int(action[i].item()) for i, a in enumerate(agents)}
