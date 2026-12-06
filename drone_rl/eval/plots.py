"""Plots for evaluation results (Member 4).

matplotlib is imported lazily inside each function so importing this module (and
the rest of :mod:`drone_rl.eval`) never requires it. Training-curve plots that
read Member 3's logs are intentionally *not* here — only policy/episode results,
which depend on nothing from training.
"""
from __future__ import annotations

import math

# a small, colour-blind-safe categorical palette (consistent across figures)
PALETTE = ["#4269d0", "#efb118", "#6cc5b0", "#ff725c", "#a463f2", "#9c9c9c"]


def _lazy_mpl():
    import matplotlib
    matplotlib.use("Agg")  # headless; callers may override before importing
    import matplotlib.pyplot as plt
    return plt


def plot_metric_bars(results: dict, keys=None, save_path: str | None = None):
    """Grouped bar chart comparing policies across metrics (mean ± std).

    ``results`` maps policy name -> aggregate dict (from
    :func:`drone_rl.eval.metrics.aggregate`). Returns the matplotlib Figure.
    """
    plt = _lazy_mpl()
    names = list(results)
    if keys is None:
        keys = ["victim_report_rate", "coverage_fraction", "duplicate_ratio"]
    keys = [k for k in keys if any(k in results[n] for n in names)]

    n = len(keys)
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows),
                             squeeze=False)
    for i, k in enumerate(keys):
        ax = axes[i // cols][i % cols]
        means = [results[nm].get(k, {}).get("mean", math.nan) for nm in names]
        stds = [results[nm].get(k, {}).get("std", 0.0) for nm in names]
        colors = [PALETTE[j % len(PALETTE)] for j in range(len(names))]
        ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_title(k.replace("_", " "))
        ax.grid(axis="y", alpha=0.3)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


def plot_time_series(step_logs: dict, key: str = "coverage_fraction",
                     save_path: str | None = None):
    """Mean trajectory of a per-step metric, one line per policy.

    ``step_logs`` maps policy name -> list of episodes, each a list of per-step
    dicts (the ``step_log`` from :func:`runner.run_episode`). Shorter episodes are
    padded with their final value so every curve spans the longest episode.
    """
    plt = _lazy_mpl()
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, episodes) in enumerate(step_logs.items()):
        series = [[d[key] for d in ep] for ep in episodes if ep]
        if not series:
            continue
        # Episodes end at different times (for example when every drone is depleted).
        # Carry each episode's last value forward instead of cutting all curves to the
        # shortest episode, which would hide most of the run.
        L = max(len(s) for s in series)
        arr = np.array([s + [s[-1]] * (L - len(s)) for s in series], float)
        mean = arr.mean(0)
        ax.plot(range(L), mean, label=name, color=PALETTE[i % len(PALETTE)])
        ax.fill_between(range(L), mean - arr.std(0), mean + arr.std(0),
                        color=PALETTE[i % len(PALETTE)], alpha=0.15)
    ax.set_xlabel("step")
    ax.set_ylabel(key.replace("_", " "))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


def plot_ood(ood_results: dict, key: str = "victim_report_rate",
             save_path: str | None = None):
    """Bar chart of one metric across OOD suites (from :func:`runner.run_ood`)."""
    plt = _lazy_mpl()
    labels = list(ood_results)
    means = [ood_results[l].get(key, {}).get("mean", math.nan) for l in labels]
    stds = [ood_results[l].get(key, {}).get("std", 0.0) for l in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(labels)), means, yerr=stds, capsize=4,
           color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(key.replace("_", " "))
    ax.set_title(f"OOD generalization: {key.replace('_', ' ')}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig
