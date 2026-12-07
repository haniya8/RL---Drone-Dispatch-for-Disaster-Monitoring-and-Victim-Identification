"""Shared helpers for the experiment scripts.

Heavy imports (drone_rl, torch) are kept inside functions so that pure
post-processing scripts (aggregate.py) run without the simulator installed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PRESETS = {
    "small": "configs/small.yaml",
    "medium": "configs/medium.yaml",
    "large": "configs/large.yaml",
}

# Metrics reported in the tables of the report.
KEY_METRICS = [
    "victim_report_rate", "coverage_fraction", "mean_victim_delay",
    "duplicate_ratio", "collision", "drones_depleted", "steps", "return",
]


def load_cfg(path=None):
    """EnvConfig from a YAML path, or the built-in small default."""
    from drone_rl.env.config import EnvConfig
    return EnvConfig.from_yaml(str(path)) if path else EnvConfig()


def load_mappo(ckpt, cfg, device: str = "cpu", deterministic: bool = True):
    """Load a trained actor as an eval-harness policy (greedy by default)."""
    from drone_rl.env.drone_env import DroneEnv
    from drone_rl.training import MappoPolicy
    return MappoPolicy.from_checkpoint(str(ckpt), DroneEnv(cfg), device=device,
                                       deterministic=deterministic)


def _clean(o):
    """Make an object JSON-safe: numpy -> python, nan/inf -> None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def strip_logs(episodes: list[dict]) -> list[dict]:
    """Drop bulky per-step logs before saving episodes."""
    return [{k: v for k, v in ep.items() if k != "step_log"} for ep in episodes]


def mean_std(x) -> tuple[float, float]:
    a = np.asarray([v for v in x if v is not None], float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return math.nan, math.nan
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def per_seed_mean(episode_lists: list[list[dict]], key: str) -> dict[int, float]:
    """Average ``key`` over several episode lists (e.g. several checkpoints),
    keyed by evaluation seed, so policies can be compared seed-by-seed."""
    acc: dict[int, list[float]] = {}
    for eps in episode_lists:
        for ep in eps:
            v = ep.get(key)
            if v is not None and math.isfinite(v):
                acc.setdefault(int(ep["seed"]), []).append(float(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def paired_bootstrap(a: dict[int, float], b: dict[int, float],
                     n_boot: int = 10000, seed: int = 0, alpha: float = 0.05):
    """Paired bootstrap of mean(a - b) over shared evaluation seeds.

    Returns (mean_diff, ci_low, ci_high, n_pairs). The interval is the
    percentile bootstrap; if it excludes 0 the difference is unlikely to be
    an artefact of which evaluation seeds were drawn.
    """
    shared = sorted(set(a) & set(b))
    if not shared:
        return math.nan, math.nan, math.nan, 0
    d = np.array([a[s] - b[s] for s in shared], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi), int(d.size)
