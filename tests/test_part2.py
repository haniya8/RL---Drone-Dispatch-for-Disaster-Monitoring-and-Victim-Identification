"""Tests for Part 2 (Member 2): command_center, masking, observation, reward.

All tests are self-contained: they build minimal state objects or run the
full DroneEnv and inspect the behaviour of the Part-2 modules.
"""
from __future__ import annotations

import numpy as np
import pytest

from drone_rl import DroneEnv, EnvConfig
from drone_rl.env.state import ACTIVE, DEPLETED, KINDS, Detection, Drone, Victim
from drone_rl.obs_reward.command_center import CommandCenter, _DYNAMIC, _STATIC
from drone_rl.obs_reward.masking import (
    action_mask,
    is_low_battery,
)
from drone_rl.obs_reward.observation import N_CHANNELS, N_VEC, build_obs, local_shape
from drone_rl.obs_reward.reward import W, compute_reward

def _make_env(seed: int = 0, **kw) -> DroneEnv:
    kw.setdefault("max_steps", 100)
    cfg = EnvConfig(**kw)
    env = DroneEnv(cfg)
    env.reset(seed=seed)
    return env


def _random_step(env: DroneEnv, rng: np.random.Generator):
    obs = {a: build_obs(env.state_obj, a) for a in env.agents}
    acts = {a: int(rng.choice(np.flatnonzero(obs[a]["action_mask"]))) for a in env.agents}
    return env.step(acts)

class TestCommandCenter:

    def test_init_all_zero(self):
        cc = CommandCenter(8, 8)
        for k in KINDS:
            assert (cc.known[k] == 0).all()
            assert (cc.last_report[k] == -1).all()
        assert cc.false_positives_reported == 0

    def test_known_any_empty(self):
        cc = CommandCenter(4, 4)
        assert not cc.known_any().any()

    def test_last_report_any_empty(self):
        cc = CommandCenter(4, 4)
        assert (cc.last_report_any() == -1).all()

    def test_new_detection_true_victim_unreported(self):
        env = _make_env(seed=5)
        s = env.state_obj
        v = s.victims[0]
        v.reported_step = None
        assert s.cc.is_new_detection("victim", v.pos, v.id, 0, 20, s.victims)

    def test_new_detection_true_victim_already_reported(self):
        env = _make_env(seed=5)
        s = env.state_obj
        v = s.victims[0]
        v.reported_step = 3  
        assert not s.cc.is_new_detection("victim", v.pos, v.id, 5, 20, s.victims)

    def test_new_detection_false_positive_unknown_cell(self):
        env = _make_env(seed=5)
        s = env.state_obj
        assert s.cc.is_new_detection("victim", (0, 0), None, 0, 20, s.victims)

    def test_new_detection_false_positive_known_cell(self):
        env = _make_env(seed=5)
        s = env.state_obj
        s.cc.known["victim"][0, 0] = 0.9   
        assert not s.cc.is_new_detection("victim", (0, 0), None, 0, 20, s.victims)

    def test_new_detection_static_hazard_unknown(self):
        env = _make_env(seed=5)
        s = env.state_obj
        assert s.cc.is_new_detection("blocked_road", (1, 1), None, 0, 20, s.victims)

    def test_new_detection_static_hazard_already_known(self):
        env = _make_env(seed=5)
        s = env.state_obj
        s.cc.known["rubble"][2, 2] = 0.8
        assert not s.cc.is_new_detection("rubble", (2, 2), None, 10, 20, s.victims)

    def test_new_detection_dynamic_fresh(self):
        env = _make_env(seed=5)
        s = env.state_obj
        assert s.cc.is_new_detection("fire", (3, 3), None, 5, 20, s.victims)

    def test_new_detection_dynamic_stale(self):
        env = _make_env(seed=5)
        s = env.state_obj
        s.cc.known["flood"][4, 4] = 0.7
        s.cc.last_report["flood"][4, 4] = 0
        assert s.cc.is_new_detection("flood", (4, 4), None, 25, 20, s.victims)

    def test_new_detection_dynamic_fresh_not_stale(self):
        env = _make_env(seed=5)
        s = env.state_obj
        s.cc.known["fire"][1, 1] = 0.6
        s.cc.last_report["fire"][1, 1] = 10
        assert not s.cc.is_new_detection("fire", (1, 1), None, 15, 20, s.victims)

    def test_receive_true_victim_sets_reported_step(self):
        env = _make_env(seed=7, false_positive_rate=0.0, detect_prob_scan=1.0,
                        detect_prob_passive=1.0, rubble_occlusion=0.0)
        s = env.state_obj
        v = s.victims[0]
        det = Detection("victim", v.pos, 0.9, s.t, v.id)
        events = s.cc.receive([det], step=5, agent="drone_0", state=s)
        assert any(e["type"] == "VICTIM_REPORTED" and e["victim_id"] == v.id
                   for e in events)
        assert v.reported_step == 5

    def test_receive_true_victim_delay_correct(self):
        env = _make_env(seed=7)
        s = env.state_obj
        v = s.victims[0]
        det = Detection("victim", v.pos, 0.9, detect_step=2, victim_id=v.id)
        events = s.cc.receive([det], step=10, agent="drone_0", state=s)
        rep = next(e for e in events if e["type"] == "VICTIM_REPORTED")
        assert rep["delay"] == 8   # 10 - 2

    def test_receive_true_victim_no_duplicate_report(self):
        env = _make_env(seed=7)
        s = env.state_obj
        v = s.victims[0]
        det = Detection("victim", v.pos, 0.9, detect_step=1, victim_id=v.id)
        s.cc.receive([det], step=3, agent="drone_0", state=s)
        events2 = s.cc.receive([det], step=5, agent="drone_1", state=s)
        assert not any(e["type"] == "VICTIM_REPORTED" for e in events2)

    def test_receive_false_positive_increments_counter(self):
        env = _make_env(seed=7)
        s = env.state_obj
        det = Detection("victim", (0, 0), 0.4, detect_step=0, victim_id=None)
        events = s.cc.receive([det], step=1, agent="drone_0", state=s)
        assert any(e["type"] == "FALSE_VICTIM_REPORTED" for e in events)
        assert s.cc.false_positives_reported == 1

    def test_receive_new_hazard_blocked_road(self):
        env = _make_env(seed=7)
        s = env.state_obj
        det = Detection("blocked_road", (2, 2), 1.0, detect_step=0)
        events = s.cc.receive([det], step=1, agent="drone_0", state=s)
        rep = next(e for e in events if e["type"] == "HAZARD_REPORTED")
        assert rep["kind"] == "blocked_road"
        assert not rep["is_update"]
        assert s.cc.known["blocked_road"][2, 2] > 0

    def test_receive_static_hazard_no_duplicate(self):
        env = _make_env(seed=7)
        s = env.state_obj
        det = Detection("rubble", (3, 3), 0.9, detect_step=0)
        s.cc.receive([det], step=1, agent="drone_0", state=s)
        events2 = s.cc.receive([det], step=5, agent="drone_1", state=s)
        assert not any(e["type"] == "HAZARD_REPORTED" for e in events2)

    def test_receive_dynamic_update(self):
        env = _make_env(seed=7)
        s = env.state_obj
        det = Detection("fire", (1, 1), 0.9, detect_step=0)
        s.cc.receive([det], step=1, agent="drone_0", state=s)
        s.cc.last_report["fire"][1, 1] = 0  # simulate stale
        det2 = Detection("fire", (1, 1), 0.8, detect_step=25)
        events = s.cc.receive([det2], step=25, agent="drone_0", state=s)
        rep = next(e for e in events if e["type"] == "HAZARD_REPORTED")
        assert rep["is_update"]

    def test_coverage_fraction_increases(self):
        env = _make_env(seed=9)
        s = env.state_obj
        assert s.cc.coverage_fraction() == 0.0
        det = Detection("fire", (5, 5), 0.9, detect_step=0)
        s.cc.receive([det], step=1, agent="drone_0", state=s)
        assert s.cc.coverage_fraction() > 0.0

    def test_mean_victim_delay_nan_when_empty(self):
        env = _make_env(seed=9)
        import math
        assert math.isnan(env.state_obj.cc.mean_victim_report_delay())

    def test_mean_victim_delay_correct(self):
        env = _make_env(seed=9)
        s = env.state_obj
        v = s.victims[0]
        det = Detection("victim", v.pos, 0.9, detect_step=0, victim_id=v.id)
        s.cc.receive([det], step=10, agent="drone_0", state=s)
        assert s.cc.mean_victim_report_delay() == 10.0

    def test_unreported_victim_count(self):
        env = _make_env(seed=9)
        s = env.state_obj
        total = len(s.victims)
        assert s.cc.unreported_victim_count(s.victims) == total
        v = s.victims[0]
        det = Detection("victim", v.pos, 0.9, detect_step=0, victim_id=v.id)
        s.cc.receive([det], step=1, agent="drone_0", state=s)
        assert s.cc.unreported_victim_count(s.victims) == total - 1

    def test_summary_keys_present(self):
        env = _make_env(seed=9)
        s = env.state_obj
        summary = s.cc.summary(s.victims, current_step=10)
        for key in ("cc/victims_reported", "cc/victims_total",
                    "cc/victim_report_rate", "cc/false_positives",
                    "cc/coverage_fraction"):
            assert key in summary, f"Missing key: {key}"

class TestMasking:

    def test_mask_never_all_false(self):
        env = _make_env(seed=0)
        rng = np.random.default_rng(1)
        obs, _ = env.reset(seed=0)
        for _ in range(50):
            obs, *_ = _random_step(env, rng)
            for a in env.possible_agents:
                mask = action_mask(env.state_obj, a)
                assert mask.any(), f"{a} mask is all-False"

    def test_depleted_drone_mask(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].status = DEPLETED
        mask = action_mask(s, "drone_0")
        expected = np.zeros(7, bool)
        expected[6] = True
        assert np.array_equal(mask, expected)

    def test_no_battery_no_move(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].battery = 0.0
        mask = action_mask(s, "drone_0")
        assert not any(mask[0:4])   # no movement

    def test_report_masked_when_no_pending(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].pending = []
        mask = action_mask(s, "drone_0")
        assert not mask[5]  # REPORT = 5

    def test_report_valid_when_pending(self):
        env = _make_env(seed=0, false_positive_rate=0.0,
                        detect_prob_passive=1.0, detect_prob_scan=1.0,
                        rubble_occlusion=0.0)
        env.reset(seed=0)
        s = env.state_obj
        v = s.victims[0]
        s.drones["drone_0"].pending = [
            Detection("victim", v.pos, 0.9, s.t, v.id)
        ]
        s.drones["drone_0"].battery = s.cfg.report_cost + 1.0
        mask = action_mask(s, "drone_0")
        assert mask[5]

    def test_recharge_valid_only_on_station(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        cfg = s.cfg
        non_station = None
        for r in range(cfg.grid_h):
            for c in range(cfg.grid_w):
                if not s.stations[r, c]:
                    non_station = (r, c)
                    break
            if non_station:
                break
        s.drones["drone_0"].pos = non_station
        s.drones["drone_0"].battery = 10.0
        mask = action_mask(s, "drone_0")
        assert not mask[6], "RECHARGE must not be valid off-station"

    def test_recharge_valid_on_station_partial_battery(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        station = s.station_list[0]
        s.drones["drone_0"].pos = station
        s.drones["drone_0"].battery = 10.0  # below capacity
        mask = action_mask(s, "drone_0")
        assert mask[6]

    def test_recharge_invalid_at_full_battery_on_station(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        station = s.station_list[0]
        s.drones["drone_0"].pos = station
        s.drones["drone_0"].battery = s.cfg.battery_capacity  # full
        mask = action_mask(s, "drone_0")
        assert not mask[6]

    def test_low_battery_flag(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].battery = s.cfg.low_battery_frac * s.cfg.battery_capacity
        assert is_low_battery(s, "drone_0")
        s.drones["drone_0"].battery = s.cfg.low_battery_frac * s.cfg.battery_capacity + 0.1
        assert not is_low_battery(s, "drone_0")

    def test_mask_shape_and_dtype(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        for a in env.possible_agents:
            mask = action_mask(env.state_obj, a)
            assert mask.shape == (7,)
            assert mask.dtype == bool

class TestObservation:

    def test_local_shape_correct(self):
        env = _make_env(seed=0)
        obs, _ = env.reset(seed=0)
        cfg = env.cfg
        expected = local_shape(cfg)
        for a in env.possible_agents:
            assert obs[a]["local"].shape == expected, f"Bad local shape for {a}"

    def test_vec_shape_correct(self):
        env = _make_env(seed=0)
        obs, _ = env.reset(seed=0)
        for a in env.possible_agents:
            assert obs[a]["vec"].shape == (N_VEC,)

    def test_action_mask_shape(self):
        env = _make_env(seed=0)
        obs, _ = env.reset(seed=0)
        for a in env.possible_agents:
            assert obs[a]["action_mask"].shape == (7,)

    def test_obs_in_valid_range(self):
        env = _make_env(seed=0)
        rng = np.random.default_rng(2)
        obs, _ = env.reset(seed=0)
        for _ in range(30):
            for a in env.possible_agents:
                loc = obs[a]["local"]
                assert loc.min() >= 0.0 and loc.max() <= 1.0, (
                    f"local out of [0,1]: min={loc.min()} max={loc.max()}")
            obs, *_ = _random_step(env, rng)

    def test_valid_channel_zero_in_padding(self):
        env = _make_env(seed=0)
        obs, _ = env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].pos = (0, 0)
        obs_corner = build_obs(s, "drone_0")
        R = env.cfg.obs_radius
        assert obs_corner["local"][0, 0, 0] == 0.0, "Top-left padding must be 0"

    def test_station_channel_always_known(self):
        env = _make_env(seed=0)
        obs, _ = env.reset(seed=0)
        s = env.state_obj
        for a in env.possible_agents:
            full_obs = build_obs(s, a)
            R = env.cfg.obs_radius
            assert full_obs["local"][4, R, R] == 1.0

    def test_shape_constant_across_grid_sizes(self):
        small = EnvConfig(grid_h=16, grid_w=16, n_drones=3, max_steps=20)
        large = EnvConfig(grid_h=32, grid_w=32, n_drones=8, max_steps=20)
        for cfg in (small, large):
            env = DroneEnv(cfg)
            obs, _ = env.reset(seed=0)
            assert obs["drone_0"]["local"].shape == (N_CHANNELS, 7, 7)
            assert obs["drone_0"]["vec"].shape == (N_VEC,)

    def test_battery_fraction_in_vec(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        s.drones["drone_0"].battery = 20.0
        obs = build_obs(s, "drone_0")
        expected = 20.0 / s.cfg.battery_capacity
        assert abs(obs["vec"][2] - expected) < 1e-5

    def test_rubble_blocked_road_channels_appear_after_sensing(self):
        env = _make_env(seed=42, grid_h=16, grid_w=16)
        env.reset(seed=42)
        s = env.state_obj
        cfg = s.cfg

        from drone_rl.env.state import BLOCKED_ROAD, RUBBLE
        d = s.drones["drone_0"]
        R = cfg.obs_radius
        r0, c0 = d.pos
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < cfg.grid_h and 0 <= nc < cfg.grid_w:
                    if s.terrain[nr, nc] in (BLOCKED_ROAD, RUBBLE):
                        d.seen[nr, nc] = True  
                        obs = build_obs(s, "drone_0")
                        ch = 2 if s.terrain[nr, nc] == BLOCKED_ROAD else 3
                        wr, wc = dr + R, dc + R
                        assert obs["local"][ch, wr, wc] == 1.0, (
                            f"Channel {ch} not set at ({nr},{nc})")
                        return  
        pytest.skip("No rubble or blocked road near station for this seed")

    def test_victim_seen_confidence_in_pending(self):
        env = _make_env(seed=0)
        env.reset(seed=0)
        s = env.state_obj
        v = s.victims[0]
        conf = 0.85
        s.drones["drone_0"].pending = [
            Detection("victim", v.pos, conf, s.t, v.id)
        ]
        obs = build_obs(s, "drone_0")
        vi, vj = v.pos
        d_pos = s.drones["drone_0"].pos
        R = s.cfg.obs_radius
        wr = vi - d_pos[0] + R
        wc = vj - d_pos[1] + R
        if 0 <= wr < 2 * R + 1 and 0 <= wc < 2 * R + 1:
            assert abs(obs["local"][7, wr, wc] - conf) < 1e-5


class TestReward:

    def _stub_state(self, n_agents=3, n_victims=0, detected=True):
        from types import SimpleNamespace

        names = [f"drone_{i}" for i in range(n_agents)]
        return SimpleNamespace(
            cfg=EnvConfig(),
            drones={a: SimpleNamespace(status=ACTIVE, pending=[]) for a in names},
            battery_spent={a: 0.0 for a in names},
            victims=[SimpleNamespace(detected_step=0 if detected else None)
                     for _ in range(n_victims)],
        )

    def test_no_events_zero_reward(self):
        s = self._stub_state()
        r = compute_reward(s, [])
        assert all(v == 0.0 for v in r.values())

    def test_victim_reported_base_reward(self):
        s = self._stub_state()
        events = [{"type": "VICTIM_REPORTED", "agent": "drone_0",
                   "victim_id": 0, "delay": 0}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["victim_reported"] + W["victim_reported_fast_bonus"])

    def test_victim_reported_at_fast_horizon(self):
        s = self._stub_state()
        delay = int(W["fast_horizon"])
        events = [{"type": "VICTIM_REPORTED", "agent": "drone_0",
                   "victim_id": 0, "delay": delay}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["victim_reported"])

    def test_victim_reported_beyond_horizon(self):
        s = self._stub_state()
        events = [{"type": "VICTIM_REPORTED", "agent": "drone_0",
                   "victim_id": 0, "delay": int(W["fast_horizon"]) + 100}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["victim_reported"])

    def test_victim_detected_true(self):
        s = self._stub_state()
        events = [{"type": "VICTIM_DETECTED", "agent": "drone_1",
                   "victim_id": 1, "confidence": 0.9, "is_false_positive": False}]
        r = compute_reward(s, events)
        assert r["drone_1"] == pytest.approx(W["victim_detected"] * 0.9)

    def test_victim_detected_false_positive_no_reward(self):
        s = self._stub_state()
        events = [{"type": "VICTIM_DETECTED", "agent": "drone_0",
                   "victim_id": None, "confidence": 0.4, "is_false_positive": True}]
        r = compute_reward(s, events)
        assert r["drone_0"] == 0.0

    def test_false_victim_reported_penalty(self):
        s = self._stub_state()
        events = [{"type": "FALSE_VICTIM_REPORTED", "agent": "drone_2"}]
        r = compute_reward(s, events)
        assert r["drone_2"] == pytest.approx(W["false_victim_reported"])
        assert W["false_victim_reported"] < 0

    def test_hazard_new_report(self):
        s = self._stub_state()
        events = [{"type": "HAZARD_REPORTED", "agent": "drone_0",
                   "kind": "fire", "cell": (1, 1), "delay": 0, "is_update": False}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["hazard_reported_new"])

    def test_hazard_update_report(self):
        s = self._stub_state()
        events = [{"type": "HAZARD_REPORTED", "agent": "drone_1",
                   "kind": "flood", "cell": (2, 2), "delay": 5, "is_update": True}]
        r = compute_reward(s, events)
        assert r["drone_1"] == pytest.approx(W["hazard_reported_update"])

    def test_new_cell_reward(self):
        s = self._stub_state()
        events = [{"type": "NEW_AREA_COVERED", "agent": "drone_0", "n_cells": 4}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["new_cell"] * 4)

    def test_duplicate_cell_penalty(self):
        s = self._stub_state()
        events = [{"type": "DUPLICATE_COVERAGE", "agent": "drone_1", "n_cells": 3}]
        r = compute_reward(s, events)
        assert r["drone_1"] == pytest.approx(W["duplicate_cell"] * 3)
        assert r["drone_1"] < 0

    def test_low_battery_return_bonus(self):
        s = self._stub_state()
        events = [{"type": "LOW_BATTERY_RETURN", "agent": "drone_0", "battery_frac": 0.1}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["low_battery_return"])
        assert W["low_battery_return"] > 0

    def test_depleted_penalty(self):
        s = self._stub_state()
        events = [{"type": "DEPLETED", "agent": "drone_2"}]
        r = compute_reward(s, events)
        assert r["drone_2"] == pytest.approx(W["depleted"])
        assert W["depleted"] < 0

    def test_collision_penalty_per_drone(self):
        s = self._stub_state()
        events = [{"type": "COLLISION", "cell": (3, 3),
                   "agents": ["drone_0", "drone_1"]}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["collision"])
        assert r["drone_1"] == pytest.approx(W["collision"])
        assert W["collision"] < 0

    def test_invalid_action_penalty(self):
        s = self._stub_state()
        events = [{"type": "INVALID_ACTION", "agent": "drone_0", "action": 4}]
        r = compute_reward(s, events)
        assert r["drone_0"] == pytest.approx(W["invalid_action"])
        assert W["invalid_action"] < 0

    def test_battery_efficiency_penalty(self):
        s = self._stub_state()
        s.battery_spent = {"drone_0": 5.0, "drone_1": 0.0, "drone_2": 0.0}
        r = compute_reward(s, [])
        assert r["drone_0"] == pytest.approx(W["battery_spent"] * 5.0)
        assert r["drone_1"] == 0.0

    def test_all_agents_present_in_output(self):
        s = self._stub_state(n_agents=5)
        r = compute_reward(s, [])
        assert set(r.keys()) == set(s.drones.keys())

    def test_depleted_penalty_larger_than_fast_bonus(self):
        assert abs(W["depleted"]) > W["victim_reported_fast_bonus"]

    def test_victim_reward_larger_than_exploration(self):
        assert W["victim_reported"] > W["new_cell"] * 50

    def test_weights_signs_sane(self):
        assert W["victim_reported"] > 0
        assert W["victim_reported_fast_bonus"] > 0
        assert W["false_victim_reported"] < 0
        assert W["new_cell"] > 0
        assert W["duplicate_cell"] < 0
        assert W["depleted"] < 0
        assert W["collision"] < 0
        assert W["invalid_action"] < 0
        assert W["battery_spent"] < 0
        assert W["low_battery_return"] > 0

class TestLowBatteryIntegration:

    def test_low_battery_return_event_emitted(self):
        env = _make_env(seed=0, max_steps=200)
        env.reset(seed=0)
        s = env.state_obj
        cfg = s.cfg
        station = s.station_list[0]
        s.drones["drone_0"].pos = station
        s.drones["drone_0"].battery = cfg.low_battery_frac * cfg.battery_capacity - 0.1
        acts = {a: 6 for a in env.possible_agents}   
        _, _, _, _, info = env.step(acts)
        events = info["drone_0"]["events"]
        assert any(e["type"] == "LOW_BATTERY_RETURN" and e["agent"] == "drone_0"
                   for e in events), "LOW_BATTERY_RETURN not emitted"

    def test_no_low_battery_event_above_threshold(self):
        env = _make_env(seed=0, max_steps=200)
        env.reset(seed=0)
        s = env.state_obj
        cfg = s.cfg
        station = s.station_list[0]
        s.drones["drone_0"].pos = station
        # Set battery just above the threshold
        s.drones["drone_0"].battery = cfg.low_battery_frac * cfg.battery_capacity + 1.0
        acts = {a: 6 for a in env.possible_agents}
        _, _, _, _, info = env.step(acts)
        events = info["drone_0"]["events"]
        assert not any(e["type"] == "LOW_BATTERY_RETURN" and e["agent"] == "drone_0"
                       for e in events)

    def test_low_battery_return_earns_reward(self):
        env = _make_env(seed=0, max_steps=200, n_drones=1, n_stations=1, n_victims=4)
        env.reset(seed=0)
        s = env.state_obj
        cfg = s.cfg
        station = s.station_list[0]
        s.drones["drone_0"].pos = station
        s.drones["drone_0"].battery = cfg.low_battery_frac * cfg.battery_capacity * 0.5
        acts = {"drone_0": 6}  
        _, rewards, _, _, info = env.step(acts)
        assert any(e["type"] == "LOW_BATTERY_RETURN" for e in info["drone_0"]["events"])
        assert rewards["drone_0"] > 0, (
            f"Expected positive reward for LOW_BATTERY_RETURN, got {rewards['drone_0']}")



class TestEndToEnd:

    @pytest.mark.parametrize("seed", [0, 42, 100, 999])
    def test_full_rollout_no_crash(self, seed):
        env = _make_env(seed=seed)
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        done = False
        steps = 0
        while not done and steps < 100:
            obs, rew, term, trunc, info = _random_step(env, rng)
            assert all(np.isfinite(r) for r in rew.values()), f"Non-finite reward at step {steps}"
            for a in env.possible_agents:
                assert action_mask(env.state_obj, a).any()
            done = any(term.values()) or any(trunc.values())
            steps += 1

    def test_fire_flood_no_overlap_throughout(self):
        env = _make_env(seed=7)
        rng = np.random.default_rng(7)
        obs, _ = env.reset(seed=7)
        for _ in range(60):
            if not env.agents:
                break
            _random_step(env, rng)
            s = env.state_obj
            assert not (s.fire & s.flood).any(), "fire and flood overlap"

    def test_obs_space_contains_obs(self):
        env = _make_env(seed=5)
        obs, _ = env.reset(seed=5)
        for a in env.possible_agents:
            assert env.observation_space(a).contains(obs[a]), (f"Observation for {a} outside declared space")

    def test_cc_victim_count_monotone_decreasing(self):
        env = _make_env(seed=3, detect_prob_passive=1.0, detect_prob_scan=1.0,
                        rubble_occlusion=0.0, false_positive_rate=0.0)
        rng = np.random.default_rng(3)
        obs, _ = env.reset(seed=3)
        s = env.state_obj
        prev_unreported = env.cfg.n_victims
        for _ in range(50):
            if not env.agents:
                break
            _random_step(env, rng)
            cur = s.cc.unreported_victim_count(s.victims)
            assert cur <= prev_unreported, "Unreported victim count increased!"
            prev_unreported = cur