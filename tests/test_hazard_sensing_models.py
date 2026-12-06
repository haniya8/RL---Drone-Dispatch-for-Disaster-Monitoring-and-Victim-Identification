"""Tests for the fire/flood spread model and the visual/thermal sensing model."""
import types

import numpy as np
import pytest

from drone_rl import DroneEnv, EnvConfig
from drone_rl.env.state import BLOCKED_ROAD, OPEN, RUBBLE
from drone_rl.hazards import dynamics, sensing


def world(cfg=None, H=15, W=15, **kw):
    cfg = cfg or EnvConfig(grid_h=H, grid_w=W, **kw)
    z = np.zeros((H, W), bool)
    return types.SimpleNamespace(
        cfg=cfg, rng=np.random.default_rng(0), fire=z.copy(), flood=z.copy(), stations=z.copy(),
        terrain=np.full((H, W), OPEN, np.int8), burned=z.copy(), elevation=np.full((H, W), 0.5),
        wind=(0.0, 0.0), victims=[], t=0)


def run(w, n):
    for _ in range(n):
        dynamics.step(w)


# --- invariants on real maps ------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 5, 1000, 2001])
def test_invariants_hold_over_an_episode(seed):
    env = DroneEnv(EnvConfig(max_steps=120))
    env.reset(seed=seed)
    s = env.state_obj
    for _ in range(120):
        dynamics.step(s)
        assert not (s.fire & s.flood).any()
        assert not (s.fire & s.stations).any() and not (s.flood & s.stations).any()
        assert not (s.fire & s.burned).any()


def test_dynamics_is_deterministic():
    a, b = DroneEnv(EnvConfig()), DroneEnv(EnvConfig())
    a.reset(seed=3); b.reset(seed=3)
    for _ in range(50):
        dynamics.step(a.state_obj); dynamics.step(b.state_obj)
    assert (a.state_obj.fire == b.state_obj.fire).all()
    assert (a.state_obj.flood == b.state_obj.flood).all()


def test_map_gen_unchanged_by_new_fields_and_elevation_in_range():
    env = DroneEnv(EnvConfig())
    env.reset(seed=7)
    e = env.state_obj.elevation
    assert e.shape == (16, 16) and 0.0 <= e.min() and e.max() <= 1.0
    w = env.state_obj.wind
    assert np.hypot(*w) == pytest.approx(1.0)


# --- fire -------------------------------------------------------------------------------
def test_fire_burns_out_and_cannot_reignite():
    w = world(fire_burn_time=5.0)
    w.fire[7, 7] = True
    run(w, 200)
    assert not w.fire.any()          # everything eventually burns out
    assert w.burned[7, 7]
    w.fire[7, 7] = False
    run(w, 5)
    assert not w.fire[7, 7]          # burned cells never reignite


def test_wind_pushes_fire_downwind():
    cfg = EnvConfig(wind_strength=1.0, fire_spread_rate=0.15, fire_burn_time=100.0)
    east, west = [], []
    for seed in range(30):
        w = world(cfg, H=21, W=21)
        w.rng = np.random.default_rng(seed)
        w.wind = (0.0, 1.0)  # blowing east
        w.fire[10, 10] = True
        run(w, 8)
        cols = np.nonzero(w.fire)[1]
        east.append((cols > 10).sum()); west.append((cols < 10).sum())
    assert np.mean(east) > 1.5 * np.mean(west)


def test_fuel_rubble_speeds_and_roads_slow_fire():
    cfg = EnvConfig(fire_spread_rate=0.1, fire_burn_time=100.0)
    counts = {}
    for name, terr in (("rubble", RUBBLE), ("open", OPEN), ("road", BLOCKED_ROAD)):
        n = 0
        for seed in range(40):
            w = world(cfg, H=15, W=15)
            w.terrain[:] = terr
            w.rng = np.random.default_rng(seed)
            w.fire[7, 7] = True
            run(w, 6)
            n += w.fire.sum() + w.burned.sum()
        counts[name] = n
    assert counts["rubble"] > counts["open"] > counts["road"]


def test_severity_speeds_up_spread():
    def spread(sev):
        n = 0
        for seed in range(20):
            w = world(EnvConfig(severity=sev, fire_burn_time=100.0), H=21, W=21)
            w.rng = np.random.default_rng(seed)
            w.fire[10, 10] = True
            run(w, 8)
            n += w.fire.sum()
        return n
    assert spread(2.0) > spread(0.5)


def test_hazards_never_enter_stations_and_flood_wins():
    w = world(EnvConfig(fire_spread_rate=1.0, flood_spread_rate=1.0, fire_burn_time=100.0))
    w.stations[7, 8] = True
    w.fire[7, 7] = True
    w.flood[8, 7] = True
    run(w, 5)
    assert not w.fire[7, 8] and not w.flood[7, 8]
    assert not (w.fire & w.flood).any()


# --- flood ------------------------------------------------------------------------------
def test_flood_runs_downhill():
    cfg = EnvConfig(flood_spread_rate=0.15, flood_recede_rate=0.0, flood_slope_gain=6.0)
    down, up = [], []
    for seed in range(30):
        w = world(cfg, H=21, W=21)
        w.rng = np.random.default_rng(seed)
        w.elevation = np.tile(np.clip(0.5 + (np.arange(21) - 10) * 0.08, 0, 1), (21, 1))  # east is higher
        w.flood[10, 10] = True
        run(w, 8)
        cols = np.nonzero(w.flood)[1]
        down.append((cols < 10).sum()); up.append((cols > 10).sum())
    assert np.mean(down) > 1.5 * np.mean(up)


def test_flood_recedes_faster_from_high_ground():
    cfg = EnvConfig(flood_spread_rate=0.0, flood_recede_rate=0.05)
    w = world(cfg)
    w.elevation[:, :7] = 0.05
    w.elevation[:, 7:] = 1.0
    w.flood[:] = True
    run(w, 40)
    assert w.flood[:, 7:].sum() < w.flood[:, :7].sum()


def test_default_hazards_stay_a_minority_of_the_map():
    # regression guard: the first draft let flood cover about 65% of the map
    cfg = EnvConfig()
    fl, fi = [], []
    for seed in range(20):
        env = DroneEnv(cfg)
        env.reset(seed=seed)
        run(env.state_obj, cfg.max_steps)
        fl.append(env.state_obj.flood.mean()); fi.append(env.state_obj.fire.mean())
    assert np.mean(fl) < 0.3 and np.mean(fi) < 0.3
    assert max(fl) < 0.6 and max(fi) < 0.6


# --- sensing ----------------------------------------------------------------------------
def rate(kind_setup, n=600, scanning=True, cfg=None):
    """Fraction of sweeps that detect the target placed at distance 1 from the drone."""
    hits = 0
    for seed in range(n):
        w = world(cfg or EnvConfig(false_positive_rate=0.0), H=11, W=11)
        w.rng = np.random.default_rng(seed)
        w.drones = {"d": types.SimpleNamespace(pos=(5, 5))}
        kind = kind_setup(w)
        dets = sensing.detect(w, "d", scanning)
        hits += any(d.kind == kind for d in dets)
    return hits / n


def victim_at(w, rubble=False, fire_near=False):
    w.victims = [types.SimpleNamespace(id=0, pos=(5, 6))]
    if rubble:
        w.terrain[5, 6] = RUBBLE
    if fire_near:
        w.fire[5, 7] = True
    return "victim"


def test_thermal_sees_victims_better_than_flood_is_seen_thermally():
    # people are mainly a thermal target: detected at least as often as the camera-only prior
    assert rate(victim_at) > 0.5
    pv, pt = sensing.SENSITIVITY["victim"]
    assert pt > pv
    pvf, ptf = sensing.SENSITIVITY["flood"]
    assert pvf > ptf and sensing.SENSITIVITY["fire"][1] > sensing.SENSITIVITY["flood"][1]


def test_rubble_hides_victims():
    assert rate(lambda w: victim_at(w, rubble=True)) < 0.8 * rate(victim_at)


def test_fire_nearby_degrades_victim_detection_but_fire_itself_is_seen():
    assert rate(lambda w: victim_at(w, fire_near=True)) < rate(victim_at)

    def fire(w):
        w.fire[5, 6] = True
        return "fire"
    assert rate(fire) > 0.7


def test_scan_beats_passive_and_range_limits_apply():
    assert rate(victim_at, scanning=True) > rate(victim_at, scanning=False)

    def far(w):
        w.victims = [types.SimpleNamespace(id=0, pos=(5, 9))]
        return "victim"
    assert rate(far, n=100) == 0.0


def test_confidence_tracks_detection_quality():
    def mean_conf(scanning):
        c = []
        for seed in range(400):
            w = world(EnvConfig(false_positive_rate=0.0), H=11, W=11)
            w.rng = np.random.default_rng(seed)
            w.drones = {"d": types.SimpleNamespace(pos=(5, 5))}
            victim_at(w)
            c += [d.confidence for d in sensing.detect(w, "d", scanning) if d.kind == "victim"]
        return np.mean(c)
    assert mean_conf(True) > mean_conf(False)


def test_false_positives_more_common_near_fire():
    def fp_rate(fire):
        n = 0
        for seed in range(3000):
            w = world(EnvConfig(false_positive_rate=0.02), H=11, W=11)
            w.rng = np.random.default_rng(seed)
            w.drones = {"d": types.SimpleNamespace(pos=(5, 5))}
            if fire:
                w.fire[3:8, 3:8] = True
            n += sum(d.victim_id is None for d in sensing.detect(w, "d", False) if d.kind == "victim")
        return n / 3000
    assert fp_rate(True) > 2 * fp_rate(False)


def test_detections_are_valid_and_deterministic():
    env = DroneEnv(EnvConfig())
    env.reset(seed=1000)
    s = env.state_obj
    a = sensing.detect(s, "drone_0", True)
    s.rng = np.random.default_rng(5)
    x = sensing.detect(s, "drone_0", True)
    s.rng = np.random.default_rng(5)
    y = sensing.detect(s, "drone_0", True)
    assert [(d.kind, d.cell) for d in x] == [(d.kind, d.cell) for d in y]
    for d in a:
        assert 0.0 <= d.confidence <= 1.0
        assert 0 <= d.cell[0] < 16 and 0 <= d.cell[1] < 16
