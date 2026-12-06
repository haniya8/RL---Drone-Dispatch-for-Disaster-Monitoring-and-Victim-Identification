"""Smoke tests for Member 3's MAPPO training (fast, CPU, a couple of updates).

Skipped automatically if torch is not installed, so the rest of the suite still
runs in a torch-free environment.
"""
from __future__ import annotations

import csv
import os

import pytest

torch = pytest.importorskip("torch")

from drone_rl.baselines.base import valid_actions
from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.eval import run_episode
from drone_rl.training import MAPPO, MappoPolicy, TrainConfig
from drone_rl.training.rollout import RolloutWorker, compute_gae
from drone_rl.training.train import train

import numpy as np


def _tiny_tcfg(log_dir: str, **kw) -> TrainConfig:
    base = TrainConfig(
        total_env_steps=256, rollout_steps=128, epochs=2, minibatches=2,
        actor_hidden=32, critic_hidden=32, device="cpu", log_dir=log_dir,
        checkpoint_interval=0, eval_interval=0, seed=0)
    return base.replace(**kw)


def test_networks_shapes_and_masking():
    env = DroneEnv(EnvConfig())
    learner = MAPPO(env, _tiny_tcfg("runs/_t"))
    obs, _ = env.reset(seed=1000)
    local, vec, mask = learner.obs_to_tensors(obs)
    logits = learner.actor(local, vec, mask)
    assert logits.shape == (learner.n_agents, learner.n_actions)
    # invalid actions must be driven to -inf so they get ~0 probability
    probs = torch.softmax(logits, dim=-1)
    invalid = mask < 0.5
    assert torch.all(probs[invalid] < 1e-6)


def test_compute_gae_simple():
    # no bootstrapping, single step rewards, gamma=1, lambda=1
    adv, ret = compute_gae([1.0, 1.0], [0.0, 0.0], [0.0, 1.0],
                           last_value=0.0, gamma=1.0, lam=1.0)
    # step1 ends the episode (done=1): adv = reward only
    assert np.isclose(adv[1], 1.0)
    # step0: reward + discounted next advantage (done0=0): 1 + 1 = 2
    assert np.isclose(adv[0], 2.0)
    assert np.allclose(ret, adv)  # values are zero


def test_rollout_batch_shapes():
    env = DroneEnv(EnvConfig())
    tcfg = _tiny_tcfg("runs/_t")
    learner = MAPPO(env, tcfg)
    worker = RolloutWorker(env, learner, tcfg, seed=0)
    batch, stats = worker.collect(tcfg.rollout_steps)
    T, n = tcfg.rollout_steps, learner.n_agents
    assert batch["local"].shape[:2] == (T, n)
    assert batch["action"].shape == (T, n)
    assert batch["adv"].shape == (T,)
    assert batch["state"].shape[0] == T
    assert "ep_return_mean" in stats


def test_update_runs_and_returns_stats():
    env = DroneEnv(EnvConfig())
    tcfg = _tiny_tcfg("runs/_t")
    learner = MAPPO(env, tcfg)
    worker = RolloutWorker(env, learner, tcfg, seed=0)
    batch, _ = worker.collect(tcfg.rollout_steps)
    stats = learner.update(batch)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"):
        assert k in stats and np.isfinite(stats[k])


def test_train_writes_checkpoint_and_csv(tmp_path):
    log_dir = str(tmp_path / "run")
    tcfg = _tiny_tcfg(log_dir, total_env_steps=256, rollout_steps=128)
    final = train(tcfg)
    assert os.path.exists(final)
    csv_path = os.path.join(log_dir, "metrics.csv")
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1 and "entropy" in rows[0]


def test_trained_policy_evaluates_through_member4_harness(tmp_path):
    log_dir = str(tmp_path / "run")
    final = train(_tiny_tcfg(log_dir))
    env = DroneEnv(EnvConfig())
    pol = MappoPolicy.from_checkpoint(final, env, device="cpu")
    # it is a valid Policy: actions respect the mask
    obs, _ = env.reset(seed=1000)
    actions = pol.act(obs)
    for a, act in actions.items():
        assert act in valid_actions(obs[a]["action_mask"])
    # and runs an episode through the eval runner
    m = run_episode(env, pol, seed=1000)
    assert m["policy"] == "mappo"
    assert 0.0 <= m["victim_report_rate"] <= 1.0
