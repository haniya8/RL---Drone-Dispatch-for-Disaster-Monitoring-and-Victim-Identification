"""Tests for Member 4's baselines and evaluation stack.

These cover the pieces that do not depend on Member 3's training code:
baselines, metrics, the policy-agnostic runner, seeds/OOD, and rendering.
"""
from __future__ import annotations

import numpy as np
import pytest

from drone_rl.baselines import BASELINES, make_baseline
from drone_rl.baselines.base import valid_actions
from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.eval import aggregate, compare, ood_variants, run_episode
from drone_rl.eval.seeds import TEST, VAL
from drone_rl.eval.seeds import test as seed_test
from drone_rl.eval.seeds import val as seed_val

SEEDS = list(range(1000, 1004))


@pytest.fixture
def cfg():
    return EnvConfig()


@pytest.mark.parametrize("name", list(BASELINES))
def test_baseline_actions_respect_mask(cfg, name):
    """Every baseline must only ever return a currently-valid action."""
    env = DroneEnv(cfg)
    obs, _ = env.reset(seed=1000)
    pol = make_baseline(name)
    pol.reset(seed=1000)
    for _ in range(60):
        actions = pol.act(obs)
        assert set(actions) == set(env.agents)
        for a, act in actions.items():
            assert act in valid_actions(obs[a]["action_mask"]), (name, a, act)
        obs, _, terms, truncs, _ = env.step(actions)
        if all(terms.values()) or all(truncs.values()):
            break


@pytest.mark.parametrize("name", list(BASELINES))
def test_episode_runs_and_metrics_present(cfg, name):
    env = DroneEnv(cfg)
    m = run_episode(env, make_baseline(name), seed=1000)
    for key in ("victim_report_rate", "coverage_fraction", "mean_victim_delay",
                "duplicate_ratio", "collision", "return", "steps", "policy"):
        assert key in m
    assert 0.0 <= m["victim_report_rate"] <= 1.0
    assert 0.0 <= m["coverage_fraction"] <= 1.0
    assert m["steps"] >= 1
    assert m["policy"] == name


def test_runner_is_deterministic(cfg):
    env = DroneEnv(cfg)
    a = run_episode(env, make_baseline("heuristic", seed=7), seed=1000)
    b = run_episode(env, make_baseline("heuristic", seed=7), seed=1000)
    assert a["return"] == b["return"]
    assert a["victims_reported"] == b["victims_reported"]
    assert a["coverage_fraction"] == b["coverage_fraction"]


def test_aggregate_nan_safe():
    eps = [
        {"x": 1.0, "y": float("nan")},
        {"x": 3.0, "y": 2.0},
    ]
    agg = aggregate(eps)
    assert agg["x"]["mean"] == 2.0
    assert agg["x"]["n"] == 2
    assert agg["y"]["mean"] == 2.0  # nan dropped
    assert agg["y"]["n"] == 1


def test_compare_shapes(cfg):
    pols = {n: make_baseline(n) for n in ("random", "heuristic")}
    res = compare(cfg, pols, SEEDS)
    assert set(res) == {"random", "heuristic"}
    for name in res:
        assert len(res[name]["episodes"]) == len(SEEDS)
        assert "victim_report_rate" in res[name]["aggregate"]


def test_seed_split_is_fixed():
    assert VAL[0] == 1000 and VAL[-1] == 1099 and len(VAL) == 100
    assert TEST[0] == 2000 and TEST[-1] == 2099 and len(TEST) == 100
    assert seed_val(3) == [1000, 1001, 1002]
    assert seed_test(2) == [2000, 2001]


def test_ood_variants_observation_shape_constant(cfg):
    """Size-independent obs: the actor input shape is identical across OOD."""
    variants = ood_variants(cfg, n_seeds=1)
    shapes = set()
    for _label, (vcfg, seeds) in variants.items():
        env = DroneEnv(vcfg)
        obs, _ = env.reset(seed=seeds[0])
        a0 = next(iter(obs))
        shapes.add((obs[a0]["local"].shape, obs[a0]["vec"].shape))
    assert len(shapes) == 1, f"obs shape drifted across OOD configs: {shapes}"


def test_step_log_collected(cfg):
    env = DroneEnv(cfg)
    m = run_episode(env, make_baseline("coverage"), seed=1000,
                    collect_step_log=True)
    assert len(m["step_log"]) == int(m["steps"])
    assert all(0.0 <= d["coverage_fraction"] <= 1.0 for d in m["step_log"])


def test_replay_render_frame(cfg, tmp_path):
    env = DroneEnv(cfg.replace(record=True))
    from drone_rl.eval import replay
    run_episode(env, make_baseline("random"), seed=1000)
    assert len(env.trajectory) >= 2
    statics = replay.statics_from_env(env)
    out = tmp_path / "frame.png"
    replay.save_frame(env.trajectory, statics, -1, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plots_build_figure(cfg):
    from drone_rl.eval import plots
    pols = {n: make_baseline(n) for n in ("random", "heuristic")}
    res = compare(cfg, pols, SEEDS)
    agg = {n: res[n]["aggregate"] for n in res}
    fig = plots.plot_metric_bars(agg)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
