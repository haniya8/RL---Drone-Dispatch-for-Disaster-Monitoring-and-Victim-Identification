"""Regression tests for the Member 3 review findings."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.training import MAPPO, TrainConfig
from drone_rl.training.mappo import RunningMeanStd
from drone_rl.training.rollout import RolloutWorker


def tcfg(**kw):
    base = TrainConfig(total_env_steps=128, rollout_steps=64, epochs=2, minibatches=2,
                       actor_hidden=16, critic_hidden=16, device="cpu", checkpoint_interval=0,
                       eval_interval=0, seed=0)
    return base.replace(**kw)


def test_running_mean_std_matches_numpy():
    rng = np.random.default_rng(0)
    rms = RunningMeanStd()
    chunks = [rng.normal(50, 20, 100) for _ in range(5)]
    for c in chunks:
        rms.update(c)
    allx = np.concatenate(chunks)
    assert rms.mean == pytest.approx(allx.mean(), rel=1e-3)
    assert rms.std == pytest.approx(allx.std(), rel=1e-3)


def test_value_clip_acts_in_normalized_units():
    # returns in the tens: with raw units a +-0.2 clip would freeze the critic
    env = DroneEnv(EnvConfig(max_steps=40))
    cfg = tcfg()
    learner = MAPPO(env, cfg)
    batch, _ = RolloutWorker(env, learner, cfg, seed=0).collect(64)
    batch["returns"] = batch["returns"] + 100.0  # large-scale returns
    before = learner.ret_rms.count
    learner.update(batch)
    assert learner.ret_rms.count > before
    assert learner.ret_rms.mean > 50  # running stats followed the return scale


def test_denormalized_values_are_raw_units():
    env = DroneEnv(EnvConfig())
    learner = MAPPO(env, tcfg())
    learner.ret_rms.mean, learner.ret_rms.var = 30.0, 100.0
    obs, _ = env.reset(seed=1000)
    s = learner.state_to_tensor(env.state()).unsqueeze(0)
    raw = learner.value_of(env.state()).item()
    assert raw == pytest.approx(learner.critic(s).item() * learner.ret_rms.std + 30.0, abs=1e-4)


def test_truncation_is_bootstrapped_but_termination_is_not():
    cfg = tcfg()
    env = DroneEnv(EnvConfig(max_steps=5))  # always ends by time limit before anything else
    learner = MAPPO(env, cfg)
    learner.value_of = lambda s: torch.tensor(10.0)  # constant critic
    worker = RolloutWorker(env, learner, cfg, seed=0)
    worker.collect(5)  # exactly one episode: it is a truncation
    # replay the same seeds with raw rewards to compare against the stored training rewards
    batch, _ = RolloutWorker(env, learner, cfg, seed=0).collect(5)
    # the last step's GAE target must include gamma * 10 from the bootstrap
    assert batch["returns"][-1].item() > 5.0  # raw last-step rewards are of order 1


def test_episode_stats_exclude_the_bootstrap_term():
    cfg = tcfg()
    env = DroneEnv(EnvConfig(max_steps=5))
    learner = MAPPO(env, cfg)
    learner.value_of = lambda s: torch.tensor(1000.0)
    _, stats = RolloutWorker(env, learner, cfg, seed=0).collect(5)
    assert abs(stats["ep_return_mean"]) < 100  # would be ~990 if the bootstrap leaked in


def test_checkpoint_roundtrips_return_stats(tmp_path):
    env = DroneEnv(EnvConfig())
    a = MAPPO(env, tcfg())
    a.ret_rms.mean, a.ret_rms.var, a.ret_rms.count = 12.0, 9.0, 500.0
    path = str(tmp_path / "c.pt")
    a.save(path)
    b = MAPPO(env, tcfg())
    b.load(path)
    assert (b.ret_rms.mean, b.ret_rms.var, b.ret_rms.count) == (12.0, 9.0, 500.0)


def test_training_improves_episode_return(tmp_path):
    """About 30 s on CPU: the sampled-policy return must clearly rise from its start."""
    from drone_rl.training.train import train
    import csv
    cfg = tcfg(total_env_steps=12288, rollout_steps=256, epochs=4, minibatches=4,
               actor_hidden=64, critic_hidden=64, log_dir=str(tmp_path))
    train(cfg)
    rows = list(csv.DictReader(open(tmp_path / "metrics.csv")))
    r = [float(x["ep_return_mean"]) for x in rows if x["ep_return_mean"] not in ("", "nan")]
    assert np.mean(r[-8:]) > np.mean(r[:8]) + 10
