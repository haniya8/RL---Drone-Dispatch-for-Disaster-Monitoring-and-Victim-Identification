"""Evaluation: metrics, plots, replay, and a policy-agnostic runner (Member 4).

Importing this package pulls in only the dependency-free pieces (metrics,
runner, seeds). :mod:`drone_rl.eval.plots` and :mod:`drone_rl.eval.replay`
import matplotlib lazily, so import them explicitly when you need figures.
"""
from drone_rl.eval.metrics import (aggregate, aggregate_flat, episode_metrics,
                                    format_table)
from drone_rl.eval.runner import compare, evaluate, run_episode, run_ood
from drone_rl.eval.seeds import ood_variants, test, val

__all__ = [
    "episode_metrics", "aggregate", "aggregate_flat", "format_table",
    "run_episode", "evaluate", "compare", "run_ood",
    "val", "test", "ood_variants",
]
