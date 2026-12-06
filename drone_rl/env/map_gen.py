"""Seeded map generator (env_spec.md section 12). Owner: Member 1.

generate_map(cfg, seed) is fully determined by (cfg, seed).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, OPEN, RUBBLE

FAMILIES = ("grid_city", "organic", "dense_rubble", "riverside")
_NBRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class MapSpec:
    family: str
    seed: int
    terrain: np.ndarray
    stations: list
    fire: np.ndarray
    flood: np.ndarray
    victims: list
    elevation: np.ndarray = None
    wind: tuple = (0.0, 0.0)


def _grow(rng, H, W, start, size, forbidden):
    """Randomly grow a connected cluster of up to `size` cells from `start`."""
    cells = []
    if forbidden[start]:
        return cells
    frontier = [start]
    seen = {start}
    while frontier and len(cells) < size:
        idx = int(rng.integers(len(frontier)))
        cur = frontier.pop(idx)
        cells.append(cur)
        for dr, dc in _NBRS:
            n = (cur[0] + dr, cur[1] + dc)
            if 0 <= n[0] < H and 0 <= n[1] < W and n not in seen and not forbidden[n]:
                seen.add(n)
                frontier.append(n)
    return cells


def _cluster(rng, H, W, size, forbidden):
    """Grow a cluster from a random allowed start cell (never silently empty)."""
    free = np.argwhere(~forbidden)
    if len(free) == 0 or size <= 0:
        return []
    r, c = free[int(rng.integers(len(free)))]
    return _grow(rng, H, W, (int(r), int(c)), size, forbidden)


def _place_stations(rng, H, W, n):
    first = (int(rng.integers(H)), int(rng.integers(W)))
    stations = [first]
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    dist = np.abs(rr - first[0]) + np.abs(cc - first[1])
    while len(stations) < n:
        best = np.argwhere(dist == dist.max())
        pick = tuple(int(x) for x in best[int(rng.integers(len(best)))])
        stations.append(pick)
        dist = np.minimum(dist, np.abs(rr - pick[0]) + np.abs(cc - pick[1]))
    return stations


def _elevation(rng, H, W, flood):
    """Smooth terrain height in [0,1] (bilinearly upsampled noise); flood basins sit low."""
    coarse = rng.random((H // 6 + 2, W // 6 + 2))
    r = np.linspace(0, coarse.shape[0] - 1.001, H)
    c = np.linspace(0, coarse.shape[1] - 1.001, W)
    r0, c0 = r.astype(int), c.astype(int)
    fr, fc = (r - r0)[:, None], (c - c0)[None, :]
    a = coarse[r0][:, c0]
    b = coarse[r0][:, c0 + 1]
    d = coarse[r0 + 1][:, c0]
    e = coarse[r0 + 1][:, c0 + 1]
    elev = a * (1 - fr) * (1 - fc) + b * (1 - fr) * fc + d * fr * (1 - fc) + e * fr * fc
    elev = (elev - elev.min()) / max(1e-9, elev.max() - elev.min())
    elev[flood] *= 0.3
    return elev


def generate_map(cfg, seed: int) -> MapSpec:
    rng = np.random.default_rng([int(seed), 0])
    H, W = cfg.grid_h, cfg.grid_w
    sev = cfg.severity
    family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    # --- terrain -----------------------------------------------------------
    if family == "grid_city":
        road = (rr % 4 == 0) | (cc % 4 == 0)
        rub = (~road) & (rng.random((H, W)) < min(0.9, 0.30 * sev))
        blk = road & (rng.random((H, W)) < min(0.9, 0.08 * sev))
    elif family == "organic":
        rub = np.zeros((H, W), bool)
        for _ in range(max(1, int(round(H * W / 40 * sev)))):
            cr, ccol = int(rng.integers(H)), int(rng.integers(W))
            rad = int(rng.integers(1, 4))
            rub |= (np.abs(rr - cr) + np.abs(cc - ccol)) <= rad
        blk = rng.random((H, W)) < min(0.9, 0.05 * sev)
    elif family == "dense_rubble":
        rub = rng.random((H, W)) < min(0.9, 0.35 * sev)
        blk = rng.random((H, W)) < min(0.9, 0.06 * sev)
    else:  # riverside
        rub = rng.random((H, W)) < min(0.9, 0.12 * sev)
        blk = rng.random((H, W)) < min(0.9, 0.05 * sev)
    terrain = np.full((H, W), OPEN, np.int8)
    terrain[rub] = RUBBLE
    terrain[blk] = BLOCKED_ROAD

    # --- stations (always on open ground) ----------------------------------
    stations = _place_stations(rng, H, W, cfg.n_stations)
    station_mask = np.zeros((H, W), bool)
    for s in stations:
        terrain[s] = OPEN
        station_mask[s] = True
    near_station = np.zeros((H, W), bool)
    for s in stations:
        near_station |= (np.abs(rr - s[0]) + np.abs(cc - s[1])) <= 1

    # --- initial hazards (fire and flood never share a cell) ---------------
    n_inc = max(2, int(round(cfg.incident_density * sev * H * W)))
    flood = np.zeros((H, W), bool)
    fire = np.zeros((H, W), bool)
    mode = cfg.hazard_mode
    if mode == "both":
        n_fire = max(1, n_inc // 2)
        n_flood = max(1, n_inc - n_fire)
    elif mode == "fire":
        n_fire, n_flood = n_inc, 0
    else:  # "flood"
        n_fire, n_flood = 0, n_inc
    if family == "riverside" and n_flood > 0:
        vertical = bool(rng.integers(2))
        n_lines = H if vertical else W
        span = W if vertical else H
        pos = int(rng.integers(2, span - 2)) if span > 5 else 0
        for k in range(n_lines):
            pos = int(np.clip(pos + int(rng.integers(-1, 2)), 0, span - 2))
            for w in range(2):
                cell = (k, pos + w) if vertical else (pos + w, k)
                if not near_station[cell]:
                    flood[cell] = True
    elif n_flood > 0:
        for c in _cluster(rng, H, W, n_flood, near_station.copy()):
            flood[c] = True
    forb = near_station | flood
    if n_fire > 0:
        n_clusters = 2 if n_fire >= 4 else 1
        for k in range(n_clusters):
            size = n_fire // n_clusters + (1 if k < n_fire % n_clusters else 0)
            for c in _cluster(rng, H, W, size, forb):
                fire[c] = True
    assert not (fire & flood).any()

    # --- victims (reachable and returnable within one battery charge) ------
    nearest = np.full((H, W), 10 ** 6)
    for s in stations:
        nearest = np.minimum(nearest, np.abs(rr - s[0]) + np.abs(cc - s[1]))
    round_trip = 2 * nearest * cfg.move_cost + 2 * cfg.scan_cost + cfg.report_cost
    ok = (round_trip <= 0.9 * cfg.battery_capacity) & ~fire & ~station_mask
    if ok.sum() < cfg.n_victims:  # grid/battery combo too harsh: relax
        ok = ~fire & ~station_mask
    rub_c = [(int(x[0]), int(x[1])) for x in np.argwhere(ok & (terrain == RUBBLE))]
    oth_c = [(int(x[0]), int(x[1])) for x in np.argwhere(ok & (terrain != RUBBLE))]
    n_rub = min(int(rng.binomial(cfg.n_victims, cfg.victim_rubble_bias)), len(rub_c))
    n_oth = cfg.n_victims - n_rub
    if n_oth > len(oth_c):
        n_oth = len(oth_c)
        n_rub = min(cfg.n_victims - n_oth, len(rub_c))
    victims = []
    for pool, n in ((rub_c, n_rub), (oth_c, n_oth)):
        if n > 0:
            idx = rng.choice(len(pool), size=n, replace=False)
            victims += [pool[int(i)] for i in idx]
    order = rng.permutation(len(victims))
    victims = [victims[int(i)] for i in order]

    # separate stream: adding elevation/wind leaves existing maps unchanged
    hrng = np.random.default_rng([int(seed), 2])
    elevation = _elevation(hrng, H, W, flood)
    ang = float(hrng.uniform(0, 2 * np.pi))
    wind = (float(np.sin(ang)), float(np.cos(ang)))  # (drow, dcol)
    return MapSpec(family, int(seed), terrain, stations, fire, flood, victims, elevation, wind)
