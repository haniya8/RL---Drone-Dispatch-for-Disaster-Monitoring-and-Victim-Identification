"""Rollout collection and GAE for MAPPO (Member 3).

A :class:`RolloutWorker` steps the env continuously, auto-resetting on episode
end (sampling fresh training seeds), and returns a batch of tensors ready for
:meth:`MAPPO.update`. Advantages use the per-step **team** reward.
"""
from __future__ import annotations

import numpy as np
import torch

from drone_rl.env.config import TRAIN_SEEDS


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """Generalized advantage estimation over one rollout (numpy)."""
    T = len(rewards)
    adv = np.zeros(T, np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        next_v = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nonterminal * next_v - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    returns = adv + np.asarray(values, np.float32)
    return adv, returns


class RolloutWorker:
    def __init__(self, env, learner, tcfg, seed: int = 0):
        self.env = env
        self.learner = learner
        self.tcfg = tcfg
        self.rng = np.random.default_rng(seed)
        self._obs = None
        self._ep_return = 0.0
        self._ep_len = 0
        self._reset_env()

    def _reset_env(self):
        sd = int(self.rng.integers(TRAIN_SEEDS[0], TRAIN_SEEDS[1] + 1))
        self._obs, _ = self.env.reset(seed=sd)
        self._ep_return = 0.0
        self._ep_len = 0

    def collect(self, n_steps: int):
        """Collect ``n_steps`` env steps. Returns (batch, episode_stats)."""
        dev = self.learner.device
        locals_, vecs, masks = [], [], []
        actions_, logps, values = [], [], []
        team_rewards, dones, states = [], [], []
        ep_returns, ep_lens = [], []

        for _ in range(n_steps):
            state_vec = self.env.state()
            act_dict, action_t, logp_t, value_t = self.learner.act(
                self._obs, state_vec)

            locals_.append(np.stack([self._obs[a]["local"] for a in self.learner.agents]))
            vecs.append(np.stack([self._obs[a]["vec"] for a in self.learner.agents]))
            masks.append(np.stack([np.asarray(self._obs[a]["action_mask"])
                                   for a in self.learner.agents]))
            actions_.append(action_t.cpu().numpy())
            logps.append(logp_t.cpu().numpy())
            values.append(float(value_t.item()))
            states.append(np.asarray(state_vec, np.float32))

            nobs, rewards, terms, truncs, _ = self.env.step(act_dict)
            r = float(sum(rewards.values()))
            terminated = all(terms.values())
            done = terminated or all(truncs.values())
            if done and not terminated:
                # time-limit truncation is not a real terminal: bootstrap from the final state
                train_r = r + self.tcfg.gamma * float(self.learner.value_of(self.env.state()).item())
            else:
                train_r = r
            team_rewards.append(train_r)
            dones.append(1.0 if done else 0.0)

            self._ep_return += r
            self._ep_len += 1
            if done:
                ep_returns.append(self._ep_return)
                ep_lens.append(self._ep_len)
                self._reset_env()
            else:
                self._obs = nobs

        last_value = float(self.learner.value_of(self.env.state()).item())
        adv, returns = compute_gae(team_rewards, values, dones, last_value,
                                   self.tcfg.gamma, self.tcfg.gae_lambda)

        tf = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
        batch = {
            "local": tf(np.stack(locals_)),
            "vec": tf(np.stack(vecs)),
            "mask": tf(np.stack(masks)),
            "action": torch.as_tensor(np.stack(actions_), dtype=torch.long, device=dev),
            "logprob": tf(np.stack(logps)),
            "values": tf(values),
            "adv": tf(adv),
            "returns": tf(returns),
            "state": tf(np.stack(states)),
        }
        stats = {
            "ep_return_mean": float(np.mean(ep_returns)) if ep_returns else float("nan"),
            "ep_len_mean": float(np.mean(ep_lens)) if ep_lens else float("nan"),
            "episodes": len(ep_returns),
        }
        return batch, stats
