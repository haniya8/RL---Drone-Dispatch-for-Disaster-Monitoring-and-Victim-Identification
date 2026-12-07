"""Failure analysis: why do MAPPO episodes end early, and where does it fail?

In coverage_over_time.png the MAPPO curve stops near step 80 while the
heuristic runs the full 200 steps. The only early-termination rule in the env
(with end_when_all_reported = False) is "all drones depleted", so this script
checks that directly and breaks results down by end reason, map family and
worst-case seed.

Usage (from the repo root):
    python -m experiments.failure_analysis --ckpt final.pt --seeds 100

Outputs in --out (default results/failure):
    summary.txt             end-reason shares, per-reason metrics, map families, worst seeds
    episodes.csv            per-episode steps, end reason, depletion, report rate
    active_drones.png       mean active drones and victims reported over time
    worst_mappo_seed<N>.gif replay of MAPPO's worst test episode
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import load_cfg, load_mappo, save_json


def trace_episode(env, policy, seed: int) -> dict:
    """Run one episode, recording per-step active drones and victims reported."""
    from drone_rl.env.state import ACTIVE
    from drone_rl.eval.metrics import episode_metrics

    obs, reset_infos = env.reset(seed=seed)
    if hasattr(policy, "configure"):
        policy.configure(env.cfg)
    policy.reset(seed=seed)
    event_log = list(next(iter(reset_infos.values())).get("events", []))
    active, reported = [], []
    reason = "time_limit"
    ep_return, steps = 0.0, 0
    while env.agents and steps < env.cfg.max_steps + 1:
        obs, rewards, terms, truncs, infos = env.step(policy.act(obs))
        steps += 1
        ep_return += sum(rewards.values())
        events = infos[next(iter(infos))].get("events", [])
        event_log.extend(events)
        for e in events:
            if e.get("type") == "EPISODE_END":
                reason = e.get("reason", reason)
        s = env.state_obj
        active.append(sum(d.status == ACTIVE for d in s.drones.values()))
        reported.append(sum(v.reported_step is not None for v in s.victims))
        if all(terms.values()) or all(truncs.values()):
            break
    m = episode_metrics(env, event_log, steps, ep_return)
    m.update(seed=int(seed), map_family=env.state_obj.map_family, end_reason=reason,
             active=active, reported=reported)
    return m


def _carry(series_list: list[list[float]]) -> np.ndarray:
    L = max(len(s) for s in series_list)
    return np.array([s + [s[-1]] * (L - len(s)) for s in series_list], float)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--env-config", default=None)
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--baseline", default="heuristic")
    p.add_argument("--safe-return", action="store_true",
                   help="Evaluate with the safe-return mask on (for checkpoints trained with it).")
    p.add_argument("--out", default="results/failure")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    from drone_rl.baselines import make_baseline
    from drone_rl.env.drone_env import DroneEnv
    from drone_rl.eval import replay
    from drone_rl.eval.runner import run_episode
    from drone_rl.eval.seeds import test

    if not Path(args.ckpt).exists():
        sys.exit(f"checkpoint not found: {args.ckpt}")
    os.makedirs(args.out, exist_ok=True)
    cfg = load_cfg(args.env_config)
    if args.safe_return:
        cfg = cfg.replace(safe_return_mask=True)
    seeds = test(args.seeds)
    pols = {"mappo": load_mappo(args.ckpt, cfg, args.device),
            args.baseline: make_baseline(args.baseline)}

    env = DroneEnv(cfg)
    traces = {}
    for name, pol in pols.items():
        print(f"tracing {name} ...", flush=True)
        traces[name] = [trace_episode(env, pol, sd) for sd in seeds]

    L: list[str] = []
    for name, eps in traces.items():
        n = len(eps)
        L.append(f"\n=== {name}: {n} test episodes ===")
        by_reason = defaultdict(list)
        for e in eps:
            by_reason[e["end_reason"]].append(e)
        for reason, es in sorted(by_reason.items()):
            L.append(f"  ended by {reason:<13} {len(es):>4}/{n} ({100*len(es)/n:.0f}%)  "
                     f"mean steps {np.mean([e['steps'] for e in es]):6.1f}  "
                     f"report rate {np.mean([e['victim_report_rate'] for e in es]):.3f}  "
                     f"detected {np.mean([e['victims_detected'] for e in es]):.2f}/"
                     f"{es[0]['victims_total']:.0f}  "
                     f"depleted {np.mean([e['drones_depleted'] for e in es]):.2f}")
        # find vs report: where are victims lost?
        det = np.mean([e["victims_detected"] for e in eps])
        rep = np.mean([e["victims_reported"] for e in eps])
        tot = eps[0]["victims_total"]
        L.append(f"  victims: {det:.2f}/{tot:.0f} detected, {rep:.2f}/{tot:.0f} reported "
                 f"(lost between detection and report: {max(det-rep,0):.2f})")
        fam = defaultdict(list)
        for e in eps:
            fam[e["map_family"]].append(e)
        L.append("  by map family:")
        for f, es in sorted(fam.items()):
            L.append(f"    {str(f):<14} n={len(es):>3}  report rate "
                     f"{np.mean([e['victim_report_rate'] for e in es]):.3f}  "
                     f"depleted {np.mean([e['drones_depleted'] for e in es]):.2f}  "
                     f"return {np.mean([e['return'] for e in es]):7.1f}")
        worst = sorted(eps, key=lambda e: (e["victim_report_rate"], e["return"]))[:5]
        L.append("  5 worst seeds (report rate, return, end reason, depleted):")
        for e in worst:
            L.append(f"    seed {e['seed']}: {e['victim_report_rate']:.2f}  "
                     f"{e['return']:7.1f}  {e['end_reason']}  "
                     f"depleted {e['drones_depleted']:.0f}  steps {e['steps']:.0f}")

    text = "\n".join(L)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    with open(os.path.join(args.out, "episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed", "map_family", "end_reason", "steps",
                    "drones_depleted", "victims_detected", "victims_reported",
                    "victim_report_rate", "return"])
        for name, eps in traces.items():
            for e in eps:
                w.writerow([name, e["seed"], e["map_family"], e["end_reason"], e["steps"],
                            e["drones_depleted"], e["victims_detected"],
                            e["victims_reported"], e["victim_report_rate"], e["return"]])
    save_json({n: [{k: v for k, v in e.items() if k not in ("active", "reported")}
                   for e in eps] for n, eps in traces.items()},
              os.path.join(args.out, "episodes.json"))

    # figure: active drones and victims reported over time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from drone_rl.eval.plots import PALETTE
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, eps) in enumerate(traces.items()):
        for ax, key, ylabel in ((axes[0], "active", "active drones"),
                                (axes[1], "reported", "victims reported")):
            arr = _carry([e[key] for e in eps])
            mean, std = arr.mean(0), arr.std(0)
            ax.plot(range(arr.shape[1]), mean, label=name, color=PALETTE[i])
            ax.fill_between(range(arr.shape[1]), mean - std, mean + std,
                            color=PALETTE[i], alpha=0.15)
            ax.set_xlabel("step")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Drone survival and victim reporting over time (test seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "active_drones.png"), dpi=130, bbox_inches="tight")

    # replay GIF of the worst MAPPO episode (qualitative failure case)
    worst = sorted(traces["mappo"], key=lambda e: (e["victim_report_rate"], e["return"]))[0]
    renv = DroneEnv(cfg.replace(record=True))
    run_episode(renv, pols["mappo"], seed=worst["seed"])
    gif = os.path.join(args.out, f"worst_mappo_seed{worst['seed']}.gif")
    replay.animate(renv.trajectory, replay.statics_from_env(renv), save_path=gif)
    print(f"\nwrote results to {args.out}/ (worst MAPPO seed: {worst['seed']})")


if __name__ == "__main__":
    main()
