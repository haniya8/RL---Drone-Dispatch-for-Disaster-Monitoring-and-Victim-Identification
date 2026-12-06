"""Regression tests for defects found in review of the Member 2 submission."""
from types import SimpleNamespace

import numpy as np
import pytest

from drone_rl import DroneEnv, EnvConfig
from drone_rl.env.state import ACTIVE, DEPLETED, Detection
from drone_rl.obs_reward.masking import is_low_battery
from drone_rl.obs_reward.reward import W, compute_reward, get_weights


def fake_state(n_agents=3, n_victims=4, detected=0, cfg=None):
    names = [f"drone_{i}" for i in range(n_agents)]
    return SimpleNamespace(
        cfg=cfg or EnvConfig(),
        drones={a: SimpleNamespace(status=ACTIVE, pending=[]) for a in names},
        battery_spent={a: 0.0 for a in names},
        victims=[SimpleNamespace(detected_step=0 if i < detected else None)
                 for i in range(n_victims)],
    )


# --- missing penalty terms -----------------------------------------------------------
def test_late_detection_penalty_is_shared_and_shrinks():
    s = fake_state(n_victims=4, detected=0)
    r = compute_reward(s, [])
    assert all(v == pytest.approx(4 * W["late_detection"]) for v in r.values())
    s = fake_state(n_victims=4, detected=3)
    assert all(v == pytest.approx(W["late_detection"]) for v in compute_reward(s, []).values())
    s = fake_state(n_victims=4, detected=4)
    assert all(v == 0 for v in compute_reward(s, []).values())
    assert W["late_detection"] < 0


def test_pending_delay_penalty_only_for_active_drones():
    s = fake_state(n_victims=0)
    s.drones["drone_0"].pending = [Detection("fire", (1, 1), 0.9, 0)] * 3
    s.drones["drone_1"].pending = [Detection("fire", (1, 1), 0.9, 0)] * 2
    s.drones["drone_1"].status = DEPLETED
    r = compute_reward(s, [])
    assert r["drone_0"] == pytest.approx(3 * W["pending_delay"])
    assert r["drone_1"] == 0 and r["drone_2"] == 0
    assert W["pending_delay"] < 0


# --- configurable weights (needed for reward-component ablations) --------------------
def test_reward_weights_override_and_unknown_key():
    cfg = EnvConfig(reward_weights={"duplicate_cell": 0.0, "collision": -5.0})
    w = get_weights(cfg)
    assert w["duplicate_cell"] == 0.0 and w["collision"] == -5.0
    assert W["duplicate_cell"] != 0.0  # module defaults untouched
    s = fake_state(cfg=cfg, n_victims=0)
    ev = [{"type": "DUPLICATE_COVERAGE", "agent": "drone_0", "n_cells": 9}]
    assert compute_reward(s, ev)["drone_0"] == 0.0
    with pytest.raises(KeyError):
        get_weights(EnvConfig(reward_weights={"typo_term": 1.0}))


# --- hazard rewards must not dominate victim rewards ---------------------------------
def test_hazards_do_not_outweigh_victims_under_random_play():
    env = DroneEnv(EnvConfig())
    rng = np.random.default_rng(0)
    w = get_weights(env.cfg)
    victim_r = hazard_r = 0.0
    for seed in range(12):
        obs, _ = env.reset(seed=seed)
        while env.agents:
            obs, _, _, _, info = env.step(
                {a: int(rng.choice(np.flatnonzero(o["action_mask"]))) for a, o in obs.items()})
            for e in info["drone_0"]["events"]:
                t = e["type"]
                if t == "VICTIM_REPORTED":
                    victim_r += w["victim_reported"] + w["victim_reported_fast_bonus"] * max(
                        0.0, 1 - e["delay"] / w["fast_horizon"])
                elif t == "VICTIM_DETECTED" and not e["is_false_positive"]:
                    victim_r += w["victim_detected"] * e["confidence"]
                elif t == "HAZARD_REPORTED":
                    hazard_r += w["hazard_reported_update" if e["is_update"] else "hazard_reported_new"]
                elif t == "HAZARD_DETECTED":
                    hazard_r += w["hazard_detected"]
    assert victim_r > 0 and hazard_r < victim_r, (victim_r, hazard_r)


# --- command center summary must follow the configured refresh_age -------------------
@pytest.mark.parametrize("refresh_age", [5, 20, 40])
def test_summary_stale_count_uses_config_refresh_age(refresh_age):
    env = DroneEnv(EnvConfig(refresh_age=refresh_age))
    env.reset(seed=1)
    s = env.state_obj
    assert s.cc.refresh_age == refresh_age
    s.cc.receive([Detection("fire", (2, 2), 0.9, 0)], 0, "drone_0", s)
    step = 12
    expected = int(step >= refresh_age)
    assert s.cc.stale_dynamic_cell_count(s, step) == expected
    assert s.cc.summary(s.victims, step)["cc/stale_dynamic_cells"] == expected


# --- low-battery threshold comes from config -----------------------------------------
def test_low_battery_threshold_follows_config():
    env = DroneEnv(EnvConfig(low_battery_frac=0.5))
    env.reset(seed=0)
    s = env.state_obj
    d = s.drones["drone_0"]
    d.battery = 0.4 * s.cfg.battery_capacity
    assert is_low_battery(s, "drone_0")
    s.cfg.low_battery_frac = 0.3
    assert not is_low_battery(s, "drone_0")
