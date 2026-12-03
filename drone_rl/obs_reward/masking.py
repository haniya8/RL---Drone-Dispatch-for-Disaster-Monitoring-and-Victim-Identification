"""Action masking (env_spec.md section 3.1). Owner: Member 2."""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import (DEPLETED, N_ACTIONS, RECHARGE, REPORT, SCAN)


def action_mask(state, agent: str) -> np.ndarray:
    """bool[7]; never all-False. Index 6 doubles as the idle no-op."""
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
    if not mask.any():
        mask[RECHARGE] = True  # idle fallback
    return mask
