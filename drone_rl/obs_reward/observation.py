"""
Local observation builder 

  - Fixed size: shape does not depend on grid dimensions or number of drones.
    The same actor network generalises to any grid/team config.
  - Egocentric: centred on the acting drone; zero-padded outside the grid.
    Channel 0 ("valid") distinguishes real cells from padding.
  - Partial observability: terrain is revealed only after sensing or CC report
    (vis_terrain mask).  Drones share info only through the CC (reported_any /
    info_age channels), not via free peer-to-peer communication.

"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import ACTIVE, BLOCKED_ROAD, OPEN, RUBBLE
from drone_rl.obs_reward.masking import action_mask

N_CHANNELS: int = 12
N_VEC: int = 8

CHANNELS = (
    "valid",
    "terrain_open",
    "terrain_blocked",
    "terrain_rubble",
    "station",
    "fire_seen",
    "flood_seen",
    "victim_seen",
    "other_drones",
    "reported_any",
    "info_age",
    "visit_age",
)
assert len(CHANNELS) == N_CHANNELS


def local_shape(cfg) -> tuple:
    k = 2 * cfg.obs_radius + 1
    return (N_CHANNELS, k, k)


def build_obs(state, agent: str) -> dict:
    cfg = state.cfg
    H, W = cfg.grid_h, cfg.grid_w
    d = state.drones[agent]
    t = state.t
    cc = state.cc
    R = cfg.obs_radius
    K = 2 * R + 1

    cc_known_any = cc.known_any()
    vis_terrain: np.ndarray = d.seen | cc_known_any

    r0, c0 = d.pos
    rr, cc_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    in_sense: np.ndarray = (
        np.maximum(np.abs(rr - r0), np.abs(cc_idx - c0)) <= d.last_sense_radius
    )

    g = np.zeros((N_CHANNELS, H, W), np.float32)
    g[0] = 1.0
    g[1] = vis_terrain & (state.terrain == OPEN)
    g[2] = vis_terrain & (state.terrain == BLOCKED_ROAD)   
    g[3] = vis_terrain & (state.terrain == RUBBLE)         
    g[4] = state.stations.astype(np.float32)
    g[5] = (state.fire & in_sense).astype(np.float32)
    g[6] = (state.flood & in_sense).astype(np.float32)

    for det in d.pending:
        if det.kind == "victim":
            pi, pj = det.cell
            g[7, pi, pj] = max(float(g[7, pi, pj]), float(det.confidence))

    for name, other in state.drones.items():
        if name != agent and other.status == ACTIVE:
            g[8, other.pos[0], other.pos[1]] += 1.0
    g[8] = np.minimum(g[8], 1.0)
    g[9] = cc_known_any.astype(np.float32)
    last = cc.last_report_any()
    g[10] = np.where(
        cc_known_any,
        np.minimum((t - last.astype(np.float32)) / cfg.age_norm, 1.0),
        0.0,
    )
    
    g[11] = np.where(
    state.visit_step >= 0,
    np.minimum(
        (t - state.visit_step.astype(np.float32)) / cfg.age_norm, 1.0
    ),
    1.0,
    )
    
    padded = np.pad(g, ((0, 0), (R, R), (R, R)))   
    local = padded[:, r0 : r0 + K, c0 : c0 + K].astype(np.float32)

    nearest_station, nearest_dist = _nearest_station(state, d.pos)
    dr = nearest_station[0] - r0
    dc = nearest_station[1] - c0
    l1 = max(abs(dr) + abs(dc), 1)   

    vec = np.array(
        [
            r0 / H,                                      # 0: row position
            c0 / W,                                      # 1: col position
            d.battery / cfg.battery_capacity,            # 2: battery fraction
            (cfg.max_steps - t) / cfg.max_steps,         # 3: time remaining
            dr / l1,                                     # 4: direction to station (row)
            dc / l1,                                     # 5: direction to station (col)
            nearest_dist / (H + W),                      # 6: dist to station
            min(len(d.pending), 5) / 5.0,               # 7: pending queue fullness
        ],
        dtype=np.float32,
    )

    return {
        "local": local,
        "vec": vec,
        "action_mask": action_mask(state, agent).astype(np.int8),
    }


def _nearest_station(state, pos: tuple) -> tuple[tuple, int]:
    best_pos, best_dist = None, 10 ** 9
    for s in state.station_list:
        d = abs(s[0] - pos[0]) + abs(s[1] - pos[1])
        if d < best_dist:
            best_pos, best_dist = s, d
    return best_pos, best_dist