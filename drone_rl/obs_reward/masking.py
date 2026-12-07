"""Action masking (env_spec.md section 3.1). Owner: Member 2."""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import DEPLETED, MOVE_DELTAS, N_ACTIONS, RECHARGE, REPORT, SCAN


def _station_dist(state, pos) -> int:
    return min(abs(r - pos[0]) + abs(c - pos[1]) for r, c in state.station_list)


def action_mask(state, agent: str) -> np.ndarray:
    """bool[7]; never all-False. Index 6 doubles as the idle no-op.

    * moves need `move_cost` battery
    * SCAN needs `scan_cost` battery
    * REPORT needs a pending detection and `report_cost` battery
    * RECHARGE only on a station with a not-full battery
    A depleted drone has only index 6 set. Returning to a station before the battery runs
    out is deliberately not masked: learning it is part of the task.
    """
    cfg = state.cfg
    d = state.drones[agent]
    mask = np.zeros(N_ACTIONS, dtype=bool)

    if d.status == DEPLETED:
        mask[RECHARGE] = True
        return mask

    b = d.battery
    if b >= cfg.move_cost:
        mask[0:4] = True
    if b >= cfg.scan_cost:
        mask[SCAN] = True
    if len(d.pending) > 0 and b >= cfg.report_cost:
        mask[REPORT] = True
    if state.stations[d.pos] and b < cfg.battery_capacity:
        mask[RECHARGE] = True
    if cfg.safe_return_mask:
        # keep enough battery to fly back to the nearest station (exact on an open grid)
        reserve = cfg.safe_return_margin
        here = _station_dist(state, d.pos)
        for act, (dr, dc) in MOVE_DELTAS.items():
            if mask[act]:
                nr, nc = d.pos[0] + dr, d.pos[1] + dc
                if not (0 <= nr < cfg.grid_h and 0 <= nc < cfg.grid_w):
                    nr, nc = d.pos          # off-grid move is a no-op that still costs battery
                after = _station_dist(state, (nr, nc))
                if b - cfg.move_cost < after * cfg.move_cost + reserve:
                    mask[act] = False
        if mask[SCAN] and b - cfg.scan_cost < here * cfg.move_cost + reserve:
            mask[SCAN] = False
        if mask[REPORT] and b - cfg.report_cost < here * cfg.move_cost + reserve:
            mask[REPORT] = False

    if not mask.any():
        mask[RECHARGE] = True  # idle fallback

    return mask


def is_low_battery(state, agent: str) -> bool:
    """True when the drone's battery is at or below `cfg.low_battery_frac` of capacity."""
    d = state.drones[agent]
    return d.battery <= state.cfg.low_battery_frac * state.cfg.battery_capacity
