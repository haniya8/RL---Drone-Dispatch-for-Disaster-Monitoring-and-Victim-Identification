"""Fire and flood spread (env_spec.md section 2.2). Owner: Member 4.

Fire
  * spreads to the 4 neighbours with probability ``fire_spread_rate * severity`` per burning
    neighbour, scaled by the fuel of the target cell (rubble burns more, blocked roads are
    firebreaks) and by the wind (downwind spreads faster, upwind slower),
  * burns out after about ``fire_burn_time`` steps and the cell is then ``burned``: it cannot
    reignite.
Flood
  * spreads to the 4 neighbours with probability ``flood_spread_rate * severity`` scaled by the
    slope: water runs downhill (``flood_slope_gain``) and slowly uphill,
  * recedes from a cell with probability ``flood_recede_rate * elevation`` per step, so water
    lingers in low ground.
Invariants kept (env_spec.md): fire and flood never share a cell (flood wins), and hazards never
enter charging-station cells.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, RUBBLE

# (drow, dcol) of the direction a hazard travels from source cell to target cell
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _shift(a: np.ndarray, dr: int, dc: int, fill=0) -> np.ndarray:
    """out[i, j] = a[i - dr, j - dc]: values move by (dr, dc)."""
    out = np.full_like(a, fill)
    H, W = a.shape
    out[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] = \
        a[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
    return out


def _combine(rng, probs: list) -> np.ndarray:
    """New-event mask from independent per-direction probabilities."""
    keep = np.ones(probs[0].shape)
    for p in probs:
        keep *= 1.0 - np.clip(p, 0.0, 1.0)
    return rng.random(keep.shape) < 1.0 - keep


def fuel(state) -> np.ndarray:
    cfg = state.cfg
    f = np.ones(state.terrain.shape)
    f[state.terrain == RUBBLE] = cfg.fire_rubble_boost
    f[state.terrain == BLOCKED_ROAD] = cfg.fire_road_damping
    return f


def step(state) -> None:
    cfg = state.cfg
    rng = state.rng
    sev = cfg.severity
    H, W = state.fire.shape
    if state.burned is None:
        state.burned = np.zeros((H, W), bool)
    wind = state.wind if state.wind is not None else (0.0, 0.0)

    fire, flood = state.fire, state.flood

    # --- fire spread ---------------------------------------------------------------------
    base = cfg.fire_spread_rate * sev
    can_burn = ~(state.stations | flood | state.burned | fire)
    if base > 0 and fire.any():
        fl = fuel(state)
        probs = []
        for dr, dc in _DIRS:
            src = _shift(fire, dr, dc, False)  # is the neighbour that would push fire this way burning
            align = dr * wind[0] + dc * wind[1]
            probs.append(np.where(src, base * fl * max(0.0, 1.0 + cfg.wind_strength * align), 0.0))
        new_fire = _combine(rng, probs) & can_burn
    else:
        new_fire = np.zeros_like(fire)

    # --- burnout -------------------------------------------------------------------------
    burnt_out = fire & (rng.random(fire.shape) < 1.0 / max(1.0, cfg.fire_burn_time))

    # --- flood spread / recession --------------------------------------------------------
    fbase = cfg.flood_spread_rate * sev
    elev = state.elevation if state.elevation is not None else np.zeros((H, W))
    can_flood = ~(state.stations | flood)
    if fbase > 0 and flood.any():
        probs = []
        for dr, dc in _DIRS:
            src = _shift(flood, dr, dc, False)
            src_elev = _shift(elev, dr, dc, 0.0)
            slope = cfg.flood_slope_gain * (src_elev - elev)  # positive = water runs downhill
            probs.append(np.where(src, fbase * np.maximum(0.0, 1.0 + slope), 0.0))
        new_flood = _combine(rng, probs) & can_flood
    else:
        new_flood = np.zeros_like(flood)
    receded = flood & (rng.random(flood.shape) < cfg.flood_recede_rate * elev)

    flood = (flood & ~receded) | new_flood
    state.burned = state.burned | burnt_out
    fire = ((fire & ~burnt_out) | new_fire) & ~flood  # flood extinguishes fire
    state.flood = flood
    state.fire = fire
