"""Robustness evaluation: OOD shifts + medium/large presets, MAPPO vs baselines.

Covers the rubric items "performance across task variations / difficulty
levels" and "robustness of the learned policy under unseen conditions".

The MAPPO actor was trained on the default small config only. Here the SAME
checkpoint(s) are run, without retraining, on:
  in_dist, large_grid, more_drones, low_battery, high_severity   (seeds.ood_variants)
  medium_preset, large_preset                                    (configs/*.yaml)

Usage (from the repo root):
    python -m experiments.eval_ood --ckpt final.pt
    python -m experiments.eval_ood --ckpt runs/exp/full_1000k/seed*/final.pt --seeds 100

Outputs in --out (default results/ood):
    summary.txt          tables per suite + relative drop vs in_dist
    episodes.csv         every episode (suite, policy, seed, all metrics)
    paired_ci.csv        paired bootstrap 95% CI of (mappo - baseline) per suite
    ood_comparison.png   grouped bars: report rate, coverage, return, depleted
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

from experiments.common import (KEY_METRICS, load_cfg, load_mappo,
                                paired_bootstrap, per_seed_mean, save_json,
                                strip_logs)

CI_KEYS = ["victim_report_rate", "coverage_fraction", "return", "collision",
           "drones_depleted"]


def build_suites(n_seeds: int) -> dict:
    """label -> EnvConfig. Evaluation always uses the fixed test seeds."""
    from drone_rl.env.config import EnvConfig
    from drone_rl.eval.seeds import ood_variants
    base = EnvConfig()
    suites = {k: v[0] for k, v in ood_variants(base, n_seeds).items()}
    suites["medium_preset"] = load_cfg("configs/medium.yaml")
    suites["large_preset"] = load_cfg("configs/large.yaml")
    return suites


def _plot(agg: dict, suites: list[str], policies: list[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from drone_rl.eval.plots import PALETTE

    keys = [("victim_report_rate", "victim report rate"),
            ("coverage_fraction", "coverage fraction"),
            ("return", "team return"),
            ("drones_depleted", "drones depleted")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    width = 0.8 / max(len(policies), 1)
    for ax, (k, title) in zip(axes.ravel(), keys):
        for j, pol in enumerate(policies):
            means = [agg[s][pol].get(k, {}).get("mean", math.nan) for s in suites]
            stds = [agg[s][pol].get(k, {}).get("std", 0.0) for s in suites]
            xs = [i + (j - (len(policies) - 1) / 2) * width for i in range(len(suites))]
            ax.bar(xs, means, width * 0.95, yerr=stds, capsize=2,
                   label=pol, color=PALETTE[j % len(PALETTE)])
        ax.set_xticks(range(len(suites)))
        ax.set_xticklabels(suites, rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Zero-shot robustness (error bars: std over test episodes)")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="One or more MAPPO checkpoints (final.pt).")
    p.add_argument("--seeds", type=int, default=30,
                   help="Test seeds per suite (2000..2099 available).")
    p.add_argument("--baselines", nargs="*",
                   default=["heuristic", "coverage", "nearest", "random"])
    p.add_argument("--out", default="results/ood")
    p.add_argument("--device", default="cpu")
    p.add_argument("--safe-return", action="store_true",
                   help="Evaluate every suite (policies AND baselines) with the safe-return mask "
                        "on; required for checkpoints trained with it.")
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions instead of greedy argmax.")
    args = p.parse_args(argv)

    from drone_rl.baselines import make_baseline
    from drone_rl.eval import aggregate, evaluate, format_table
    from drone_rl.eval.seeds import test

    for c in args.ckpt:
        if not Path(c).exists():
            sys.exit(f"checkpoint not found: {c}")
    os.makedirs(args.out, exist_ok=True)

    suites = build_suites(args.seeds)
    if args.safe_return:
        suites = {k: v.replace(safe_return_mask=True) for k, v in suites.items()}
    seeds = test(args.seeds)
    base_cfg = suites["in_dist"]

    policies = {n: make_baseline(n) for n in args.baselines}
    mappo_names = []
    for i, c in enumerate(args.ckpt):
        name = "mappo" if len(args.ckpt) == 1 else f"mappo_s{i}"
        policies[name] = load_mappo(c, base_cfg, args.device,
                                    deterministic=not args.stochastic)
        mappo_names.append(name)

    # episodes[suite][policy] -> list of per-episode metric dicts
    episodes: dict[str, dict[str, list]] = {}
    for suite, cfg in suites.items():
        episodes[suite] = {}
        for name, pol in policies.items():
            print(f"[{suite}] {name} ...", flush=True)
            episodes[suite][name] = strip_logs(evaluate(cfg, pol, seeds))

    # pooled MAPPO row when several checkpoints were given
    report_policies = [n for n in policies if n not in mappo_names]
    if len(mappo_names) > 1:
        for suite in suites:
            episodes[suite]["mappo(pooled)"] = [
                ep for n in mappo_names for ep in episodes[suite][n]]
        report_policies = ["mappo(pooled)"] + report_policies
        mappo_view = "mappo(pooled)"
    else:
        report_policies = [mappo_names[0]] + report_policies
        mappo_view = mappo_names[0]

    agg = {s: {n: aggregate(episodes[s][n]) for n in episodes[s]} for s in suites}

    lines: list[str] = []
    for suite, cfg in suites.items():
        lines.append(f"\n=== {suite}: {cfg.grid_h}x{cfg.grid_w}, {cfg.n_drones} drones, "
                     f"{cfg.n_victims} victims, battery {cfg.battery_capacity}, "
                     f"severity {cfg.severity}, {len(seeds)} test seeds ===")
        lines.append(format_table({n: agg[suite][n] for n in report_policies}))

    lines.append("\n=== change vs in_dist (relative, victim_report_rate / return) ===")
    for n in report_policies:
        ref_r = agg["in_dist"][n]["victim_report_rate"]["mean"]
        ref_ret = agg["in_dist"][n]["return"]["mean"]
        for s in suites:
            r = agg[s][n]["victim_report_rate"]["mean"]
            ret = agg[s][n]["return"]["mean"]
            drop = (r - ref_r) / ref_r * 100 if ref_r else math.nan
            lines.append(f"{n:>16} {s:<14} report_rate {r:.3f} ({drop:+.1f}%)"
                         f"   return {ret:8.1f} (in_dist {ref_ret:.1f})")

    # paired bootstrap: mappo vs each baseline, per suite, same test seeds
    ci_rows = []
    mappo_lists = lambda s: ([episodes[s][n] for n in mappo_names])
    lines.append("\n=== paired bootstrap 95% CI of (mappo - baseline), per suite ===")
    for s in suites:
        for b in args.baselines:
            for k in CI_KEYS:
                a_ = per_seed_mean(mappo_lists(s), k)
                b_ = per_seed_mean([episodes[s][b]], k)
                d, lo, hi, n = paired_bootstrap(a_, b_)
                ci_rows.append({"suite": s, "baseline": b, "metric": k,
                                "mean_diff": d, "ci_low": lo, "ci_high": hi,
                                "n_pairs": n,
                                "excludes_zero": bool(lo > 0 or hi < 0)})
                if k in ("victim_report_rate", "return"):
                    flag = "*" if (lo > 0 or hi < 0) else " "
                    lines.append(f"{s:<14} vs {b:<10} {k:<20} {d:+9.3f} "
                                 f"[{lo:+.3f}, {hi:+.3f}] {flag}")
    lines.append("(* = interval excludes 0)")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # raw episodes + CI table
    metric_cols = sorted({k for s in episodes for n in episodes[s]
                          for ep in episodes[s][n] for k, v in ep.items()
                          if isinstance(v, (int, float)) and k != "seed"})
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["suite", "policy", "seed", "map_family"] + metric_cols)
        for s in episodes:
            for n in episodes[s]:
                for ep in episodes[s][n]:
                    w.writerow([s, n, ep["seed"], ep.get("map_family", "")]
                               + [ep.get(k, "") for k in metric_cols])
    with open(os.path.join(args.out, "paired_ci.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, list(ci_rows[0]))
        w.writeheader()
        w.writerows(ci_rows)
    save_json({s: {n: agg[s][n] for n in agg[s]} for s in agg},
              os.path.join(args.out, "aggregate.json"))

    _plot(agg, list(suites), report_policies, os.path.join(args.out, "ood_comparison.png"))
    print(f"\nwrote results to {args.out}/")


if __name__ == "__main__":
    main()
