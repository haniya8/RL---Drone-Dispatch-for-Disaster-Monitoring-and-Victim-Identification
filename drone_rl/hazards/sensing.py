"""Simulated visual/thermal detection (env_spec.md section 5). Owner: Member 4.

Default implementation so the env runs end to end; Member 4 may replace it as
long as `detect` keeps its signature.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, RUBBLE, Detection


def detect(state, agent: str, scanning: bool) -> list:
    cfg = state.cfg
    d = state.drones[agent]
    rng = state.rng
    t = state.t
    r = cfg.sense_radius_scan if scanning else cfg.sense_radius_passive
    r0, c0 = d.pos
    H, W = cfg.grid_h, cfg.grid_w
    ra, rb = max(0, r0 - r), min(H, r0 + r + 1)
    ca, cb = max(0, c0 - r), min(W, c0 + r + 1)
    out = []

    for i in range(ra, rb):
        for j in range(ca, cb):
            dist = max(abs(i - r0), abs(j - c0))
            conf = max(0.5, 1.0 - 0.15 * dist)
            if state.fire[i, j]:
                out.append(Detection("fire", (i, j), conf, t))
            if state.flood[i, j]:
                out.append(Detection("flood", (i, j), conf, t))
            tv = state.terrain[i, j]
            if tv == BLOCKED_ROAD:
                out.append(Detection("blocked_road", (i, j), conf, t))
            elif tv == RUBBLE:
                out.append(Detection("rubble", (i, j), conf, t))

    base = cfg.detect_prob_scan if scanning else cfg.detect_prob_passive
    for v in state.victims:
        i, j = v.pos
        dist = max(abs(i - r0), abs(j - c0))
        if dist > r:
            continue
        p = base * (1.0 - 0.25 * dist / (r + 1))
        if state.terrain[i, j] == RUBBLE:
            p *= 1.0 - cfg.rubble_occlusion
        if rng.random() < p:
            conf = float(np.clip(rng.normal(0.8, 0.1), 0.3, 1.0))
            out.append(Detection("victim", v.pos, conf, t, v.id))

    if rng.random() < cfg.false_positive_rate:
        cell = (int(rng.integers(ra, rb)), int(rng.integers(ca, cb)))
        out.append(Detection("victim", cell, float(rng.uniform(0.3, 0.6)), t, None))
    return out
