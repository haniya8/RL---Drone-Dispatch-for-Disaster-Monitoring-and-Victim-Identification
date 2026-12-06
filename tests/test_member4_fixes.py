"""Regression tests for defects found in review of the Member 4 submission."""
import math

import numpy as np
import pytest

from drone_rl import DroneEnv, EnvConfig
from drone_rl.baselines import BASELINES, make_baseline
from drone_rl.baselines.base import (CH_VALID, CH_VISIT_AGE, BatteryManager, Policy,
                                      stalest_neighbor_move)
from drone_rl.env.state import EAST, NORTH, RECHARGE, SOUTH
from drone_rl.eval import aggregate, evaluate, run_episode
from drone_rl.eval.metrics import episode_metrics
from drone_rl.eval.seeds import val


def window(visit_value=0.0, K=7):
    local = np.zeros((12, K, K), np.float32)
    local[CH_VALID] = 1.0
    local[CH_VISIT_AGE] = visit_value
    return local


def vec(row=0.5, col=0.5, battery=1.0, drow=0.0, dcol=0.0, dist_cells=0, span=32):
    return np.array([row, col, battery, 0.5, drow, dcol, dist_cells / span, 0.0], np.float32)


ALL = np.ones(7, np.int8)


# --- the proposal's four baselines are all present -----------------------------------
def test_proposal_baselines_registered():
    assert {"random", "coverage", "nearest", "heuristic"} <= set(BASELINES)


# --- coverage baseline must not move drones in lockstep -------------------------------
def test_coverage_drones_sharing_a_start_cell_diverge():
    cfg = EnvConfig()
    env = DroneEnv(cfg)
    obs, _ = env.reset(seed=1000)
    s = env.state_obj
    shared = [a for a in s.drones if s.drones[a].pos == s.drones["drone_0"].pos]
    assert len(shared) >= 2, "test seed no longer puts two drones on one station"
    pol = make_baseline("coverage")
    pol.configure(cfg)
    pol.reset(seed=1000)
    apart = False
    for _ in range(15):
        obs, *_ = env.step(pol.act(obs))
        apart |= len({s.drones[a].pos for a in shared}) == len(shared)
    # before the fix they chose identical actions forever and never separated
    assert apart


def test_coverage_baseline_collisions_stay_low():
    cfg = EnvConfig()
    eps = evaluate(cfg, make_baseline("coverage"), val(6))
    # lockstep drones produced about 72 collisions per episode before the fix
    assert aggregate(eps)["collision"]["mean"] < 40


# --- battery-aware baselines must not strand their drones -----------------------------
@pytest.mark.parametrize("name", ["coverage", "nearest", "heuristic"])
def test_battery_aware_baselines_keep_their_drones(name):
    eps = evaluate(EnvConfig(), make_baseline(name), val(8))
    # a fixed 20% return threshold used to deplete about 2.4 of 3 drones
    assert aggregate(eps)["drones_depleted"]["mean"] <= 0.5


@pytest.mark.parametrize("name", ["coverage", "nearest", "heuristic"])
def test_search_baselines_beat_random(name):
    cfg = EnvConfig()
    base = aggregate(evaluate(cfg, make_baseline("random"), val(8)))
    got = aggregate(evaluate(cfg, make_baseline(name), val(8)))
    assert got["victim_report_rate"]["mean"] > base["victim_report_rate"]["mean"] + 0.2
    assert got["coverage_fraction"]["mean"] > base["coverage_fraction"]["mean"] + 0.2


def test_battery_manager_goes_home_recharges_then_leaves():
    cfg = EnvConfig()
    bm = BatteryManager()
    bm.configure(cfg)
    rng = np.random.default_rng(0)
    # 10 cells from a station to the north-west with 12 of 40 units left: cannot afford more
    far = vec(battery=12 / 40, drow=-0.7, dcol=-0.7, dist_cells=10)
    mv = bm.action("a", far, ALL, rng)
    assert mv in (NORTH, 3)  # NORTH or WEST, heading to the station
    # plenty of battery close to a station: carry on exploring
    assert BatteryManager().action("b", vec(battery=0.9, dist_cells=3), ALL, rng) is None
    # on the station, below 90%: recharge
    on_station = vec(battery=0.5, dist_cells=0)
    assert bm.action("a", on_station, ALL, rng) == RECHARGE
    # recharged: released to explore again (hysteresis), and stays released
    assert bm.action("a", vec(battery=0.95, dist_cells=0), ALL, rng) is None
    assert "a" not in bm.returning


# --- exploration tie-break ------------------------------------------------------------
def test_stalest_move_prefers_the_nearest_stale_cell():
    local = window(0.0)
    c = local.shape[-1] // 2
    local[CH_VISIT_AGE][c, c + 2] = 1.0   # two cells east
    local[CH_VISIT_AGE][0, 0] = 1.0       # far corner, listed first in scan order
    assert stalest_neighbor_move(local, ALL, np.random.default_rng(0)) == EAST


def test_stalest_move_is_not_biased_to_one_direction():
    local = window(1.0)  # everything unexplored: all moves are equally good
    moves = {stalest_neighbor_move(local, ALL, np.random.default_rng(s)) for s in range(40)}
    assert len(moves) >= 3  # used to be NORTH every time


def test_nearest_policy_heads_for_the_nearest_unexplored_cell():
    pol = make_baseline("nearest")
    pol.configure(EnvConfig())
    pol.reset(seed=0)
    local = window(0.0)
    c = local.shape[-1] // 2
    local[CH_VISIT_AGE][c + 2, c] = 1.0  # two cells south
    obs = {"drone_0": {"local": local, "vec": vec(battery=1.0, dist_cells=2),
                       "action_mask": ALL.copy()}}
    obs["drone_0"]["action_mask"][5] = 0  # nothing to report
    assert pol.act(obs)["drone_0"] == SOUTH


# --- runner gives policies the task constants -----------------------------------------
def test_runner_configures_policy_before_reset():
    calls = []

    class Probe(Policy):
        name = "probe"

        def configure(self, cfg):
            calls.append(("configure", cfg.grid_h))

        def reset(self, seed=None):
            calls.append(("reset",))

        def act(self, observations):
            return {a: int(np.flatnonzero(o["action_mask"])[0]) for a, o in observations.items()}

    cfg = EnvConfig(max_steps=5, grid_h=20, grid_w=20)
    run_episode(DroneEnv(cfg), Probe(), seed=1000)
    assert calls[:2] == [("configure", 20), ("reset",)]


# --- metrics ---------------------------------------------------------------------------
def run_logged(cfg, policy, seed):
    """Run an episode, keeping the events and per-step battery spend for cross-checks."""
    env = DroneEnv(cfg)
    obs, infos = env.reset(seed=seed)
    policy.configure(cfg)
    policy.reset(seed=seed)
    log = list(next(iter(infos.values()))["events"])
    spent = 0.0
    steps = 0
    while env.agents:
        obs, _, _, _, infos = env.step(policy.act(obs))
        log.extend(infos["drone_0"]["events"])
        spent += sum(env.state_obj.battery_spent.values())
        steps += 1
    return env, log, steps, spent


def test_reset_returns_initial_sensing_events():
    env = DroneEnv(EnvConfig())
    _, infos = env.reset(seed=1000)
    types = {e["type"] for e in infos["drone_0"]["events"]}
    assert "NEW_AREA_COVERED" in types


def test_coverage_fraction_is_area_sensed_not_cells_reported():
    env, log, steps, _ = run_logged(EnvConfig(), make_baseline("heuristic"), 1000)
    m = episode_metrics(env, log, steps)
    s = env.state_obj
    assert m["coverage_fraction"] == pytest.approx((s.visit_step >= 0).mean())
    assert m["reported_fraction"] <= m["coverage_fraction"]
    assert m["reported_fraction"] == pytest.approx(s.cc.coverage_fraction())
    # every sensed cell is "new" exactly once, so the event tally must agree
    assert m["new_cells"] == (s.visit_step >= 0).sum()


def test_time_to_first_report_and_unique_victims_detected():
    env, log, steps, _ = run_logged(EnvConfig(), make_baseline("coverage"), 1001)
    m = episode_metrics(env, log, steps)
    s = env.state_obj
    reported = [v.reported_step for v in s.victims if v.reported_step is not None]
    assert reported and m["time_to_first_victim_report"] == min(reported)
    assert m["victims_detected"] == sum(v.detected_step is not None for v in s.victims)
    assert m["victims_detected"] <= m["victims_total"]
    assert m["victims_detected"] <= m["victim_detected"]  # events count a victim once per drone


def test_time_to_first_report_is_censored_when_nothing_reported():
    cfg = EnvConfig(max_steps=3)
    env, log, steps, _ = run_logged(cfg, make_baseline("random"), 1000)
    for v in env.state_obj.victims:
        v.reported_step = None
    m = episode_metrics(env, log, steps)
    assert m["time_to_first_victim_report"] == cfg.max_steps


def test_battery_used_matches_independent_accounting():
    env, log, steps, spent = run_logged(EnvConfig(), make_baseline("heuristic"), 1002)
    m = episode_metrics(env, log, steps)
    assert m["battery_used"] == pytest.approx(spent, abs=1e-6)
    assert m["battery_used"] > 0


def test_hazard_report_delay_averages_new_reports_only():
    cfg = EnvConfig(max_steps=3)
    env, _, steps, _ = run_logged(cfg, make_baseline("random"), 1000)
    ev = lambda d, upd: {"type": "HAZARD_REPORTED", "agent": "drone_0", "kind": "fire",
                         "cell": (0, 0), "delay": d, "is_update": upd}
    m = episode_metrics(env, [ev(2, False), ev(4, False), ev(100, True)], steps)
    assert m["mean_hazard_report_delay"] == pytest.approx(3.0)
    assert math.isnan(episode_metrics(env, [], steps)["mean_hazard_report_delay"])


# --- plots -----------------------------------------------------------------------------
def test_time_series_spans_the_longest_episode():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from drone_rl.eval import plots

    short = [{"coverage_fraction": x} for x in (0.1, 0.2, 0.3)]
    long = [{"coverage_fraction": x} for x in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]
    fig = plots.plot_time_series({"p": [short, long]}, "coverage_fraction")
    line = fig.axes[0].lines[0]
    assert len(line.get_xdata()) == 7  # used to be cut to 3
    assert line.get_ydata()[-1] == pytest.approx((0.3 + 0.7) / 2)  # short episode carried forward
    plt.close(fig)
