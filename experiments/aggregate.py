"""Aggregate multi-seed / ablation results into tables and figures.

Needs only numpy + matplotlib (no simulator, no torch), so it can run on any
machine after the runs and evaluations finish.

Usage (from the repo root):
    python -m experiments.aggregate --root runs/exp
    python -m experiments.aggregate --root runs/exp --only 300k      # one budget
    python -m experiments.aggregate --root runs/exp --only 1000k --out results/seeds

Outputs in --out (default results/experiments):
    table.md / table.csv         mean +- std ACROSS TRAINING SEEDS per experiment
                                 (baselines: mean +- std across test episodes, marked +)
    learning_curves.png          training return (smoothed) and greedy eval report rate
    comparison.png               bars with per-seed points, one panel per metric
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from experiments.common import KEY_METRICS, load_json, mean_std

BAR_KEYS = ["victim_report_rate", "coverage_fraction", "drones_depleted",
            "collision", "duplicate_ratio", "return"]
PALETTE = ["#4269d0", "#efb118", "#6cc5b0", "#ff725c", "#a463f2", "#9c9c9c",
           "#3ca951", "#ff8ab7", "#97bbf5", "#9c6b4e"]


def discover(root: Path, only: str | None) -> dict[str, dict[int, dict]]:
    """experiment_dir_name -> {seed: eval.json content}."""
    groups: dict[str, dict[int, dict]] = {}
    for ev in sorted(root.glob("*/seed*/eval.json")):
        exp = ev.parent.parent.name
        if only and only not in exp:
            continue
        seed = int(re.sub(r"\D", "", ev.parent.name))
        groups.setdefault(exp, {})[seed] = load_json(ev)
    return groups


def seed_means(runs: dict[int, dict], key: str) -> list[float]:
    out = []
    for r in runs.values():
        v = r["aggregate"].get(key, {}).get("mean")
        if v is not None and math.isfinite(v):
            out.append(v)
    return out


def read_curve(path: Path):
    """(env_steps, ep_return_mean, eval_steps, eval_report_rate) from metrics.csv."""
    steps, ret, e_steps, e_rr = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(float(row["env_steps"]))
            ret.append(float(row["ep_return_mean"]) if row["ep_return_mean"] not in ("", "nan") else math.nan)
            if row.get("eval_report_rate") not in (None, "", "nan"):
                e_steps.append(float(row["env_steps"]))
                e_rr.append(float(row["eval_report_rate"]))
    ret = np.array(ret)
    for i in range(1, len(ret)):          # forward-fill NaNs
        if not np.isfinite(ret[i]):
            ret[i] = ret[i - 1]
    return np.array(steps), ret, np.array(e_steps), np.array(e_rr)


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    w = max(1, min(w, len(y)))
    c = np.cumsum(np.insert(y, 0, 0.0))
    return (c[w:] - c[:-w]) / w          # len = len(y) - w + 1 (aligned to window end)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs/exp")
    p.add_argument("--only", default=None, help="Substring filter on experiment dirs, e.g. 300k")
    p.add_argument("--out", default="results/experiments")
    p.add_argument("--smooth", type=int, default=50, help="Moving-average window (updates).")
    args = p.parse_args(argv)

    root = Path(args.root)
    groups = discover(root, args.only)
    if not groups:
        sys.exit(f"no eval.json found under {root}/*/seed*/ (run experiments.train_runs first)")
    os.makedirs(args.out, exist_ok=True)

    base_path = root / "baselines_eval.json"
    baselines = load_json(base_path) if base_path.exists() else {}

    # ---------------- table ----------------
    header = ["experiment", "n_seeds"] + KEY_METRICS
    rows = []
    for exp, runs in groups.items():
        row = [exp, str(len(runs))]
        for k in KEY_METRICS:
            m, s = mean_std(seed_means(runs, k))
            row.append(f"{m:.3f} ± {s:.3f}" if math.isfinite(m) else "-")
        rows.append(row)
    for name, res in baselines.items():
        row = [f"{name} (baseline)†", "-"]
        for k in KEY_METRICS:
            a = res["aggregate"].get(k)
            row.append(f"{a['mean']:.3f} ± {a['std']:.3f}" if a and a.get("mean") is not None else "-")
        rows.append(row)

    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md.append("\nMAPPO rows: mean ± std across training seeds of per-seed test means. "
             "† baselines: mean ± std across test episodes (no training seeds).")
    text = "\n".join(md)
    print(text)
    with open(os.path.join(args.out, "table.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------------- comparison bars ----------------
    exps = list(groups)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, k in zip(axes.ravel(), BAR_KEYS):
        for i, exp in enumerate(exps):
            vals = seed_means(groups[exp], k)
            m, s = mean_std(vals)
            ax.bar(i, m, yerr=s, capsize=4, color=PALETTE[i % len(PALETTE)])
            ax.scatter([i] * len(vals), vals, color="black", s=14, zorder=3)
        if "heuristic" in baselines and k in baselines["heuristic"]["aggregate"]:
            ax.axhline(baselines["heuristic"]["aggregate"][k]["mean"], color="#444",
                       ls="--", lw=1, label="heuristic baseline")
        ax.set_xticks(range(len(exps)))
        ax.set_xticklabels(exps, rotation=30, ha="right", fontsize=8)
        ax.set_title(k.replace("_", " "))
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Per-experiment test performance (bars: mean over training seeds, "
                 "dots: individual seeds, whiskers: std)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "comparison.png"), dpi=130, bbox_inches="tight")

    # ---------------- learning curves ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, exp in enumerate(exps):
        curves, evals = [], []
        for seed in groups[exp]:
            mp = root / exp / f"seed{seed}" / "metrics.csv"
            if not mp.exists():
                continue
            st, ret, es, er = read_curve(mp)
            if len(st) < 2:
                continue
            curves.append((st, ret))
            if len(es):
                evals.append((es, er))
        color = PALETTE[i % len(PALETTE)]
        if curves:
            n = min(len(c[0]) for c in curves)
            w = min(args.smooth, n)
            grid = curves[0][0][w - 1:n]
            ys = np.array([smooth(c[1][:n], w) for c in curves])
            mean, std = ys.mean(0), ys.std(0)
            axes[0].plot(grid, mean, color=color, label=f"{exp} (n={len(curves)})")
            axes[0].fill_between(grid, mean - std, mean + std, color=color, alpha=0.15)
        if evals:
            n = min(len(e[0]) for e in evals)
            ys = np.array([e[1][:n] for e in evals])
            axes[1].plot(evals[0][0][:n], ys.mean(0), color=color, marker="o", ms=3, label=exp)
            axes[1].fill_between(evals[0][0][:n], ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0),
                                 color=color, alpha=0.15)
    axes[0].set_title(f"training episode return ({args.smooth}-update moving average)")
    axes[1].set_title("greedy eval: victim report rate (val seeds)")
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("return")
    axes[1].set_ylabel("report rate")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "learning_curves.png"), dpi=130, bbox_inches="tight")
    print(f"\nwrote table.md, table.csv, comparison.png, learning_curves.png to {args.out}/")


if __name__ == "__main__":
    main()
