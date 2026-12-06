"""MAPPO learner: shared actor + centralized critic (Member 3).

Cooperative CTDE formulation. Drones share one actor. The centralized critic
estimates the **team** return V(global_state); advantages are computed from the
per-step team reward (sum of per-agent rewards), so the shared actor is updated
with a single, well-posed team advantage. Action masking from the observation
is applied in both acting and the PPO update.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from drone_rl.training.config import TrainConfig
from drone_rl.training.networks import Actor, Critic


class RunningMeanStd:
    """Running mean/variance (Chan et al. parallel update) for return normalization."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x) -> None:
        x = np.asarray(x, np.float64)
        bm, bv, bc = x.mean(), x.var(), x.size
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var) + 1e-8)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


class MAPPO:
    def __init__(self, env, tcfg: TrainConfig, device: torch.device | None = None):
        self.tcfg = tcfg
        self.device = device or resolve_device(tcfg.device)
        self.agents = list(env.possible_agents)
        self.n_agents = len(self.agents)

        a0 = self.agents[0]
        space = env.observation_space(a0)
        c, k, _ = space["local"].shape
        vec_dim = space["vec"].shape[0]
        n_actions = env.action_space(a0).n
        state_dim = env.state_space.shape[0]  # fixed per config, no reset needed
        self.n_actions = n_actions
        # critic outputs are in normalized-return units when normalize_returns is on;
        # act()/value_of() always hand back values in raw (reward) units
        self.ret_rms = RunningMeanStd()

        self.actor = Actor(c, k, vec_dim, n_actions, tcfg.actor_hidden).to(self.device)
        self.critic = Critic(state_dim, tcfg.critic_hidden).to(self.device)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=tcfg.lr, eps=1e-5)

    # --- tensor helpers ----------------------------------------------------
    def obs_to_tensors(self, obs: dict):
        local = np.stack([obs[a]["local"] for a in self.agents])
        vec = np.stack([obs[a]["vec"] for a in self.agents])
        mask = np.stack([np.asarray(obs[a]["action_mask"]) for a in self.agents])
        t = lambda x, d=torch.float32: torch.as_tensor(x, dtype=d, device=self.device)
        return t(local), t(vec), t(mask)

    def state_to_tensor(self, state_vec: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state_vec, dtype=torch.float32, device=self.device)

    def _denorm(self, v: torch.Tensor) -> torch.Tensor:
        if not self.tcfg.normalize_returns:
            return v
        return v * self.ret_rms.std + self.ret_rms.mean

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if not self.tcfg.normalize_returns:
            return x
        return (x - self.ret_rms.mean) / self.ret_rms.std

    # --- acting (rollout collection) --------------------------------------
    @torch.no_grad()
    def act(self, obs: dict, state_vec: np.ndarray, deterministic: bool = False):
        local, vec, mask = self.obs_to_tensors(obs)
        dist = self.actor.distribution(local, vec, mask)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        logprob = dist.log_prob(action)
        value = self._denorm(self.critic(self.state_to_tensor(state_vec).unsqueeze(0)).squeeze(0))
        actions = {a: int(action[i].item()) for i, a in enumerate(self.agents)}
        return actions, action, logprob, value

    @torch.no_grad()
    def value_of(self, state_vec: np.ndarray) -> torch.Tensor:
        return self._denorm(self.critic(self.state_to_tensor(state_vec).unsqueeze(0)).squeeze(0))

    # --- PPO update --------------------------------------------------------
    def update(self, batch: dict) -> dict:
        tc = self.tcfg
        local = batch["local"]        # [T, n, C, K, K]
        vec = batch["vec"]            # [T, n, V]
        mask = batch["mask"]          # [T, n, A]
        action = batch["action"]      # [T, n]
        old_logp = batch["logprob"]   # [T, n]
        adv = batch["adv"]            # [T]
        ret = batch["returns"]        # [T]
        old_val = batch["values"]     # [T]
        state = batch["state"]        # [T, state_dim]
        T = local.shape[0]

        # critic targets live in normalized units so value clipping (clip_eps) is meaningful
        if tc.normalize_returns:
            self.ret_rms.update(ret.cpu().numpy())
        ret_n = self._norm(ret)
        old_val_n = self._norm(old_val)

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(T)
        mb = max(1, T // tc.minibatches)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0}
        n_updates = 0

        for _ in range(tc.epochs):
            np.random.shuffle(idx)
            for start in range(0, T, mb):
                sel = idx[start:start + mb]
                b = len(sel)
                sl = torch.as_tensor(sel, device=self.device)

                a_local = local[sl].reshape(b * self.n_agents, *local.shape[2:])
                a_vec = vec[sl].reshape(b * self.n_agents, -1)
                a_mask = mask[sl].reshape(b * self.n_agents, -1)
                a_action = action[sl].reshape(-1)
                a_oldlp = old_logp[sl].reshape(-1)
                a_adv = adv[sl].unsqueeze(1).expand(-1, self.n_agents).reshape(-1)

                dist = self.actor.distribution(a_local, a_vec, a_mask)
                new_lp = dist.log_prob(a_action)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - a_oldlp)
                surr1 = ratio * a_adv
                surr2 = torch.clamp(ratio, 1 - tc.clip_eps, 1 + tc.clip_eps) * a_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                new_val = self.critic(state[sl])
                if tc.value_clip:
                    v_clipped = old_val_n[sl] + torch.clamp(
                        new_val - old_val_n[sl], -tc.clip_eps, tc.clip_eps)
                    v_loss = torch.max((new_val - ret_n[sl]) ** 2,
                                       (v_clipped - ret_n[sl]) ** 2).mean()
                else:
                    v_loss = ((new_val - ret_n[sl]) ** 2).mean()

                loss = policy_loss + tc.value_coef * v_loss - tc.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    tc.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = (a_oldlp - new_lp).mean().item()
                    clip_frac = ((ratio - 1).abs() > tc.clip_eps).float().mean().item()
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += v_loss.item()
                stats["entropy"] += entropy.item()
                stats["approx_kl"] += approx_kl
                stats["clip_frac"] += clip_frac
                n_updates += 1

        for key in stats:
            stats[key] /= max(n_updates, 1)
        return stats

    # --- checkpoints -------------------------------------------------------
    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt": self.opt.state_dict(),
            "ret_rms": (self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count),
            "tcfg": self.tcfg.__dict__,
            **(extra or {}),
        }, path)

    def load(self, path: str, load_opt: bool = True) -> dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "ret_rms" in ckpt:
            self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = ckpt["ret_rms"]
        if load_opt and "opt" in ckpt:
            self.opt.load_state_dict(ckpt["opt"])
        return ckpt
