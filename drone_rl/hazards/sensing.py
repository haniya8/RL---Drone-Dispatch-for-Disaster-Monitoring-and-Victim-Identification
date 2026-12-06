"""Simulated visual + thermal detection (env_spec.md section 5). Owner: Member 4.

Each drone carries two independent sensors. For every candidate cell in range, a target of
kind k is detected if either sensor fires:

    p = q * dist_factor * (1 - (1 - pv_k * vis) * (1 - pt_k * therm))

* q is the sensor quality: ``detect_prob_scan`` while scanning, else ``detect_prob_passive``.
* dist_factor = 1 - 0.25 * dist / (r + 1) (Chebyshev distance, radius r).
* The visual sensor sees fire, flood and terrain well and people poorly (people are small).
  The thermal sensor sees people and fire well and flood and terrain barely.
* Rubble over a victim hides it from the camera (strongly) and blunts thermal contrast
  (weakly); both scale with ``rubble_occlusion``.
* Smoke: fire within 2 cells degrades the camera on non-fire targets, and fire within 1 cell
  washes out the thermal contrast of a victim.
* Detection confidence rises with the detection probability (plus noise), so strong
  detections are trusted more.
* False positives are more common near fire (heat shimmer, hot debris).
Locations carry no noise. Hazards and terrain flow through the same model, so a hazard in range
can be missed on one step and seen on the next.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import BLOCKED_ROAD, RUBBLE, Detection

# (visual, thermal) sensitivity per target kind
SENSITIVITY = {
    "fire": (0.85, 0.95),
    "flood": (0.85, 0.35),
    "blocked_road": (0.9, 0.1),
    "rubble": (0.9, 0.15),
    "victim": (0.45, 0.85),
}
SMOKE_VISUAL_LOSS = 0.5   # camera, non-fire targets within 2 cells of fire
SMOKE_THERMAL_LOSS = 0.35  # thermal contrast of victims within 1 cell of fire
FALSE_POS_FIRE_GAIN = 1.5


def _near(mask: np.ndarray, radius: int) -> np.ndarray:
    """True where `mask` has a True cell within Chebyshev `radius`."""
    H, W = mask.shape
    out = np.zeros_like(mask)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            out[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] |= \
                mask[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
    return out


def detection_prob(kind, q, dist_factor, smoke2=False, smoke1=False, rubble=False, cfg=None):
    """Probability a single sweep detects a target (exposed for tests and analysis)."""
    pv, pt = SENSITIVITY[kind]
    if smoke2 and kind != "fire":
        pv *= 1.0 - SMOKE_VISUAL_LOSS
    if kind == "victim":
        if smoke1:
            pt *= 1.0 - SMOKE_THERMAL_LOSS
        if rubble:
            occ = cfg.rubble_occlusion
            pv *= 1.0 - min(1.0, 2.0 * occ)
            pt *= 1.0 - 0.5 * occ
    return q * dist_factor * (1.0 - (1.0 - pv) * (1.0 - pt))


def _confidence(rng, p: float) -> float:
    return float(np.clip(rng.normal(0.5 + 0.4 * p, 0.08), 0.2, 1.0))


def detect(state, agent: str, scanning: bool) -> list:
    cfg = state.cfg
    d = state.drones[agent]
    rng = state.rng
    t = state.t
    r = cfg.sense_radius_scan if scanning else cfg.sense_radius_passive
    q = cfg.detect_prob_scan if scanning else cfg.detect_prob_passive
    r0, c0 = d.pos
    H, W = cfg.grid_h, cfg.grid_w
    ra, rb = max(0, r0 - r), min(H, r0 + r + 1)
    ca, cb = max(0, c0 - r), min(W, c0 + r + 1)

    # fire context (one larger window so smoke from just outside the footprint counts)
    pad = 2
    wa, wb = max(0, ra - pad), min(H, rb + pad)
    xa, xb = max(0, ca - pad), min(W, cb + pad)
    fire_w = state.fire[wa:wb, xa:xb]
    smoke2 = _near(fire_w, 2)[ra - wa:rb - wa, ca - xa:cb - xa]
    smoke1 = _near(fire_w, 1)[ra - wa:rb - wa, ca - xa:cb - xa]

    ii, jj = np.meshgrid(np.arange(ra, rb), np.arange(ca, cb), indexing="ij")
    dist = np.maximum(np.abs(ii - r0), np.abs(jj - c0))
    dfac = 1.0 - 0.25 * dist / (r + 1)
    terrain = state.terrain[ra:rb, ca:cb]

    out = []
    layers = (
        ("fire", state.fire[ra:rb, ca:cb]),
        ("flood", state.flood[ra:rb, ca:cb]),
        ("blocked_road", terrain == BLOCKED_ROAD),
        ("rubble", terrain == RUBBLE),
    )
    for kind, present in layers:
        if not present.any():
            continue
        pv, pt = SENSITIVITY[kind]
        pv_a = np.where(smoke2, pv * (1.0 - SMOKE_VISUAL_LOSS), pv) if kind != "fire" else pv
        p = q * dfac * (1.0 - (1.0 - pv_a) * (1.0 - pt))
        hit = present & (rng.random(p.shape) < p)
        for a, b in zip(*np.nonzero(hit)):
            out.append(Detection(kind, (int(ra + a), int(ca + b)), _confidence(rng, float(p[a, b])), t))

    for v in state.victims:
        i, j = v.pos
        if not (ra <= i < rb and ca <= j < cb):
            continue
        a, b = i - ra, j - ca
        p = detection_prob("victim", q, float(dfac[a, b]), bool(smoke2[a, b]), bool(smoke1[a, b]),
                           state.terrain[i, j] == RUBBLE, cfg)
        if rng.random() < p:
            out.append(Detection("victim", v.pos, _confidence(rng, p), t, v.id))

    fp = cfg.false_positive_rate * (1.0 + FALSE_POS_FIRE_GAIN * float(smoke1.mean()))
    if rng.random() < min(1.0, fp):
        cell = (int(rng.integers(ra, rb)), int(rng.integers(ca, cb)))
        out.append(Detection("victim", cell, float(rng.uniform(0.3, 0.6)), t, None))
    return out
