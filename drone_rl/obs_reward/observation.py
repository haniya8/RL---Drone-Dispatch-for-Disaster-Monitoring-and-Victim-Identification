"""Local observation builder (env_spec.md section 8). Owner: Member 2.

Output per agent: {"local": float32[C,K,K], "vec": float32[V], "action_mask": int8[7]}
Everything is egocentric and fixed-size, so it does not depend on grid size or
team size.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, OPEN, RUBBLE
from drone_rl.obs_reward.masking import action_mask

N_CHANNELS = 12
N_VEC = 8
CHANNELS = ("valid", "terrain_open", "terrain_blocked", "terrain_rubble", "station",
            "fire_seen", "flood_seen", "victim_seen", "other_drones",
            "reported_any", "info_age", "visit_age")


def local_shape(cfg):
    k = 2 * cfg.obs_radius + 1
    return (N_CHANNELS, k, k)


def _nearest_station(state, pos):
    best, bd = None, 10 ** 9
    for s in state.station_list:
        d = abs(s[0] - pos[0]) + abs(s[1] - pos[1])
        if d < bd:
            best, bd = s, d
    return best, bd


def build_obs(state, agent: str) -> dict:
    cfg = state.cfg
    H, W = cfg.grid_h, cfg.grid_w
    d = state.drones[agent]
    t = state.t
    cc = state.cc
    R = cfg.obs_radius
    K = 2 * R + 1

    known_any = cc.known_any()
    vis_terrain = d.seen | known_any
    g = np.zeros((N_CHANNELS, H, W), np.float32)
    g[0] = 1.0
    g[1] = vis_terrain & (state.terrain == OPEN)
    g[2] = vis_terrain & (state.terrain == BLOCKED_ROAD)
    g[3] = vis_terrain & (state.terrain == RUBBLE)
    g[4] = state.stations

    r0, c0 = d.pos
    rr, cc_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    in_sense = np.maximum(np.abs(rr - r0), np.abs(cc_idx - c0)) <= d.last_sense_radius
    g[5] = state.fire & in_sense
    g[6] = state.flood & in_sense
    for p in d.pending:
        if p.kind == "victim":
            g[7][p.cell] = max(g[7][p.cell], p.confidence)
    for name, other in state.drones.items():
        if name != agent and other.status == 0:
            g[8][other.pos] += 1.0
    g[8] = np.minimum(g[8], 1.0)
    g[9] = known_any
    last = cc.last_report_any()
    g[10] = np.where(known_any, np.minimum((t - last) / cfg.age_norm, 1.0), 0.0)
    g[11] = np.where(state.visit_step >= 0,
                     np.minimum((t - state.visit_step) / cfg.age_norm, 1.0), 1.0)

    padded = np.pad(g, ((0, 0), (R, R), (R, R)))  # zero pad; valid channel marks the grid
    local = padded[:, r0:r0 + K, c0:c0 + K].astype(np.float32)

    st, sd = _nearest_station(state, d.pos)
    dr, dc = st[0] - r0, st[1] - c0
    norm = max(abs(dr) + abs(dc), 1)
    vec = np.array([
        r0 / H, c0 / W,
        d.battery / cfg.battery_capacity,
        (cfg.max_steps - t) / cfg.max_steps,
        dr / norm, dc / norm,
        sd / (H + W),
        min(len(d.pending), 5) / 5.0,
    ], dtype=np.float32)

    return {"local": local, "vec": vec,
            "action_mask": action_mask(state, agent).astype(np.int8)}
