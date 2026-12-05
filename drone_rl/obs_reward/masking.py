from __future__ import annotations
import numpy as np
from drone_rl.env.state import ACTIVE, DEPLETED, N_ACTIONS, RECHARGE, REPORT, SCAN

LOW_BATTERY_FRAC: float = 0.25

def action_mask(state, agent: str) -> np.ndarray:
   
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
        mask[RECHARGE] = True  

    return mask


def is_low_battery(state, agent: str) -> bool:
    d = state.drones[agent]
    return d.battery <= LOW_BATTERY_FRAC * state.cfg.battery_capacity