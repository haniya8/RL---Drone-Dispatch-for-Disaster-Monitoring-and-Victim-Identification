"""Fire and flood spread (env_spec.md section 2.2). Owner: Member 4.

Default implementation so the env runs end to end; Member 4 may replace it as
long as `step(state)` keeps its signature and the invariants below hold:
  * fire and flood never share a cell (flood wins),
  * hazards never enter charging-station cells.
"""
from __future__ import annotations

import numpy as np


def _neighbor_count(m: np.ndarray) -> np.ndarray:
    n = np.zeros(m.shape, np.int8)
    n[1:, :] += m[:-1, :]
    n[:-1, :] += m[1:, :]
    n[:, 1:] += m[:, :-1]
    n[:, :-1] += m[:, 1:]
    return n


def _spread(rng, hazard: np.ndarray, rate: float, blocked: np.ndarray) -> np.ndarray:
    k = _neighbor_count(hazard)
    p = 1.0 - (1.0 - min(max(rate, 0.0), 1.0)) ** k
    new = (rng.random(hazard.shape) < p) & ~hazard & ~blocked
    return new


def step(state) -> None:
    cfg = state.cfg
    sev = cfg.severity
    rng = state.rng
    new_fire = _spread(rng, state.fire, cfg.fire_spread_rate * sev, state.stations | state.flood)
    new_flood = _spread(rng, state.flood, cfg.flood_spread_rate * sev, state.stations)
    flood = state.flood | new_flood
    fire = (state.fire | new_fire) & ~flood  # flood extinguishes fire
    state.flood = flood
    state.fire = fire
