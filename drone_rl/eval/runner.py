"""Evaluation harness: run any :class:`Policy` over the env (Member 4).

The harness is policy-agnostic, so the four baselines run today and Member 3's
trained MAPPO agent drops in later by implementing the same ``act`` method —
no changes here. Nothing in this module imports the training code.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.eval.metrics import aggregate, episode_metrics


def run_episode(env: DroneEnv, policy, seed: int,
                collect_step_log: bool = False) -> dict:
    """Run one episode and return its metrics.

    When ``collect_step_log`` is set, the returned dict also carries
    ``step_log``: per-step ``coverage_fraction`` / ``victims_reported`` for
    time-series plots. ``env.trajectory`` holds frames when ``cfg.record``.
    """
    obs, reset_infos = env.reset(seed=seed)
    if hasattr(policy, "configure"):
        policy.configure(env.cfg)
    policy.reset(seed=seed)
    # the initial sensing footprint is reported at reset; keep it so tallies are complete
    event_log: list = list(next(iter(reset_infos.values())).get("events", []))
    step_log: list = []
    ep_return = 0.0
    steps = 0
    max_steps = env.cfg.max_steps + 1

    while env.agents and steps < max_steps:
        actions = policy.act(obs)
        obs, rewards, terms, truncs, infos = env.step(actions)
        steps += 1
        ep_return += sum(rewards.values())
        # events are the same list object for every agent in a step
        any_agent = next(iter(infos))
        event_log.extend(infos[any_agent].get("events", []))
        if collect_step_log:
            s = env.state_obj
            step_log.append({
                "t": s.t,
                "coverage_fraction": float((s.visit_step >= 0).mean()),
                "victims_reported": sum(v.reported_step is not None
                                        for v in s.victims),
            })
        if all(terms.values()) or all(truncs.values()):
            break

    m = episode_metrics(env, event_log, steps, ep_return)
    m["seed"] = int(seed)
    m["map_family"] = env.state_obj.map_family
    m["policy"] = getattr(policy, "name", policy.__class__.__name__)
    if collect_step_log:
        m["step_log"] = step_log
    return m


def evaluate(cfg: EnvConfig, policy, seeds, collect_step_log: bool = False) -> list[dict]:
    """Run ``policy`` over ``seeds`` on one config; return per-episode metrics."""
    env = DroneEnv(cfg)
    out = []
    for sd in seeds:
        out.append(run_episode(env, policy, int(sd),
                               collect_step_log=collect_step_log))
    return out


def compare(cfg: EnvConfig, policies: dict, seeds,
            collect_step_log: bool = False) -> dict:
    """Evaluate several policies on the same seeds.

    ``policies`` maps name -> Policy. Returns
    ``{name: {"episodes": [...], "aggregate": {...}}}``.
    """
    results = {}
    for name, pol in policies.items():
        eps = evaluate(cfg, pol, seeds, collect_step_log=collect_step_log)
        results[name] = {"episodes": eps, "aggregate": aggregate(eps)}
    return results


def run_ood(variants: dict, policy) -> dict:
    """Evaluate one policy across OOD suites from :func:`seeds.ood_variants`.

    ``variants`` maps label -> ``(cfg, seeds)``. Returns label -> aggregate.
    """
    out = {}
    for label, (cfg, seeds) in variants.items():
        eps = evaluate(cfg, policy, seeds)
        out[label] = aggregate(eps)
    return out
