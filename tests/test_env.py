import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from drone_rl import DroneEnv, EnvConfig
from drone_rl.env.config import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from drone_rl.env.map_gen import generate_map

CONFIGS = {
    "small": EnvConfig(),
    "medium": EnvConfig(grid_h=24, grid_w=24, n_drones=5, n_stations=3, n_victims=14,
                        battery_capacity=50, max_steps=300),
    "large": EnvConfig(grid_h=32, grid_w=32, n_drones=8, n_stations=4, n_victims=24,
                       battery_capacity=60, max_steps=400),
}


def random_masked_action(rng, obs):
    return {a: int(rng.choice(np.flatnonzero(o["action_mask"]))) for a, o in obs.items()}


def test_parallel_api():
    parallel_api_test(DroneEnv(EnvConfig(max_steps=60)), num_cycles=300)


def test_seed_split_disjoint():
    assert TRAIN_SEEDS[1] < VAL_SEEDS[0] <= VAL_SEEDS[1] < TEST_SEEDS[0]


@pytest.mark.parametrize("name", CONFIGS)
def test_shapes_constant_across_configs(name):
    cfg = CONFIGS[name]
    env = DroneEnv(cfg)
    obs, _ = env.reset(seed=1)
    ref = DroneEnv(CONFIGS["small"])
    ref_obs, _ = ref.reset(seed=1)
    a, b = "drone_0", "drone_0"
    assert obs[a]["local"].shape == ref_obs[b]["local"].shape == (12, 7, 7)
    assert obs[a]["vec"].shape == ref_obs[b]["vec"].shape == (8,)
    assert env.state().shape == ref.state().shape
    assert env.observation_space(a).contains(obs[a])
    assert env.state_space.contains(env.state())


@pytest.mark.parametrize("name", CONFIGS)
def test_random_rollouts_invariants(name):
    cfg = CONFIGS[name].replace(max_steps=80)
    env = DroneEnv(cfg)
    rng = np.random.default_rng(0)
    seeds = list(range(0, 100, 10)) if name != "small" else list(range(100))
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, rew, term, trunc, info = env.step(random_masked_action(rng, obs))
            s = env.state_obj
            assert not (s.fire & s.flood).any(), "fire and flood overlap"
            assert not ((s.fire | s.flood) & s.stations).any(), "hazard on station"
            for d in s.drones.values():
                assert 0.0 <= d.battery <= cfg.battery_capacity + 1e-6
            assert all(np.isfinite(r) for r in rew.values())
            # sampling only from the mask must never produce invalid actions
            assert not any(e["type"] == "INVALID_ACTION" for e in info["drone_0"]["events"])
            assert all(o["action_mask"].any() for o in obs.values())
            done = any(term.values()) or any(trunc.values())
        assert env.agents == []


def test_determinism():
    def rollout():
        env = DroneEnv(EnvConfig(max_steps=50))
        rng = np.random.default_rng(5)
        obs, _ = env.reset(seed=7)
        trace = []
        for _ in range(50):
            obs, rew, term, trunc, _ = env.step(random_masked_action(rng, obs))
            trace.append((obs["drone_1"]["local"].copy(), tuple(rew.values())))
        return trace, env.state()

    (t1, s1), (t2, s2) = rollout(), rollout()
    assert np.array_equal(s1, s2)
    for (o1, r1), (o2, r2) in zip(t1, t2):
        assert np.array_equal(o1, o2) and r1 == r2


def test_map_generator_deterministic_and_valid():
    cfg = EnvConfig()
    for seed in list(range(0, 1000, 37)) + list(range(2000, 2100, 17)):
        m1, m2 = generate_map(cfg, seed), generate_map(cfg, seed)
        assert np.array_equal(m1.terrain, m2.terrain) and m1.victims == m2.victims
        assert len(m1.victims) == len(set(m1.victims)) == cfg.n_victims
        assert not (m1.fire & m1.flood).any()
        for s in m1.stations:
            assert m1.terrain[s] == 0 and not m1.fire[s] and not m1.flood[s]
        for v in m1.victims:
            assert v not in m1.stations and not m1.fire[v]


def test_battery_depletion_and_recharge():
    cfg = EnvConfig(max_steps=300, battery_capacity=10.0)
    env = DroneEnv(cfg)
    obs, _ = env.reset(seed=3)
    # fly one drone east until it cannot; others idle on their stations
    seen_depleted = False
    for _ in range(40):
        acts = {a: 6 for a in env.possible_agents}
        acts["drone_0"] = 2 if obs["drone_0"]["action_mask"][2] else 6
        obs, _, term, trunc, info = env.step(acts)
        if env.state_obj.drones["drone_0"].status == 1:
            seen_depleted = True
            break
        if any(term.values()) or any(trunc.values()):
            break
    assert seen_depleted or env.state_obj.stations[env.state_obj.drones["drone_0"].pos]


def test_report_flow_and_delay():
    env = DroneEnv(EnvConfig(max_steps=200, false_positive_rate=0.0, detect_prob_passive=1.0,
                             detect_prob_scan=1.0, rubble_occlusion=0.0))
    obs, _ = env.reset(seed=11)
    s = env.state_obj
    # teleport drone_0 next to a victim, scan, then report
    v = s.victims[0]
    s.drones["drone_0"].pos = v.pos
    acts = {a: 6 for a in env.possible_agents}
    acts["drone_0"] = 4
    obs, *_ = env.step(acts)
    assert v.detected_step is not None
    assert obs["drone_0"]["action_mask"][5] == 1
    acts["drone_0"] = 5
    _, _, _, _, info = env.step(acts)
    rep = [e for e in info["drone_0"]["events"] if e["type"] == "VICTIM_REPORTED"]
    assert any(e["victim_id"] == 0 and e["delay"] >= 0 for e in rep)
    assert v.reported_step is not None


@pytest.mark.parametrize("mode", ["both", "fire", "flood"])
def test_hazard_mode(mode):
    cfg = EnvConfig(hazard_mode=mode, max_steps=60)
    for seed in range(0, 200, 7):
        m = generate_map(cfg, seed)
        assert not (m.fire & m.flood).any()
        if mode == "fire":
            assert m.fire.any() and not m.flood.any()
        elif mode == "flood":
            assert m.flood.any() and not m.fire.any()
        else:
            assert m.fire.any() and m.flood.any()
    env = DroneEnv(cfg)
    rng = np.random.default_rng(1)
    obs, _ = env.reset(seed=3)
    while env.agents:
        obs, *_ = env.step(random_masked_action(rng, obs))
    s = env.state_obj
    if mode == "fire":
        assert not s.flood.any()
    if mode == "flood":
        assert not s.fire.any()


def test_bad_hazard_mode_rejected():
    with pytest.raises(ValueError):
        DroneEnv(EnvConfig(hazard_mode="lava"))
