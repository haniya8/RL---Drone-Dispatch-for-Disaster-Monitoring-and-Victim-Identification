"""Evaluation seed lists and OOD variants (env_spec.md section 12).

The train/val/test split is fixed and must never change. Results are reported
on the test seeds; val is for hyperparameter selection only.
"""
from __future__ import annotations

from drone_rl.env.config import TEST_SEEDS, VAL_SEEDS

VAL = list(range(VAL_SEEDS[0], VAL_SEEDS[1] + 1))
TEST = list(range(TEST_SEEDS[0], TEST_SEEDS[1] + 1))


def val(n: int | None = None) -> list[int]:
    """Validation seeds (first ``n`` if given)."""
    return VAL[:n] if n else list(VAL)


def test(n: int | None = None) -> list[int]:
    """Test seeds (first ``n`` if given)."""
    return TEST[:n] if n else list(TEST)


def ood_variants(base_cfg, n_seeds: int | None = None) -> dict:
    """Out-of-distribution evaluation suites (env_spec.md section 12).

    Returns ``{label: (cfg, seeds)}``. OOD runs the *test* seeds under shifts
    the policy never trained on: larger grids, bigger teams, tighter battery
    and higher hazard severity. The egocentric, size-independent observation is
    what makes these runnable with the same actor.
    """
    seeds = test(n_seeds)
    return {
        "in_dist": (base_cfg, seeds),
        "large_grid": (base_cfg.replace(grid_h=32, grid_w=32), seeds),
        "more_drones": (base_cfg.replace(n_drones=5), seeds),
        "low_battery": (base_cfg.replace(battery_capacity=28.0), seeds),
        "high_severity": (base_cfg.replace(severity=1.5), seeds),
    }
