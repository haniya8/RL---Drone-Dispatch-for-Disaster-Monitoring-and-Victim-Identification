"""Policy interface shared by baselines and the trained MAPPO agent (Member 4).

A `Policy` consumes the env's per-agent observations and returns one discrete
action per agent, matching the PettingZoo ``ParallelEnv`` dict-in / dict-out
shape::

    actions = policy.act(observations)   # {agent: int}

Member 3's trained agent only has to implement this same `act` method, so the
evaluation harness in ``drone_rl.eval`` runs baselines today and the learned
policy later with no changes. Every baseline here acts from the observation
dict alone (no privileged state access), so the comparison against a learned
actor is fair.

Observation layout (see env_spec.md section 8 and reports/report_part2.md):
    obs[agent] = {
        "local":       float32[12, K, K],  # egocentric, K = 2*obs_radius + 1
        "vec":         float32[8],
        "action_mask": int8[7],
    }
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from drone_rl.env.state import (EAST, NORTH, RECHARGE, REPORT, SCAN, SOUTH,
                                 WEST)

# --- local-channel indices (env_spec.md 8.1) -------------------------------
CH_VALID = 0
CH_TERRAIN_OPEN = 1
CH_TERRAIN_BLOCKED = 2
CH_TERRAIN_RUBBLE = 3
CH_STATION = 4
CH_FIRE = 5
CH_FLOOD = 6
CH_VICTIM = 7
CH_OTHER_DRONES = 8
CH_REPORTED = 9
CH_INFO_AGE = 10
CH_VISIT_AGE = 11

# --- vec-feature indices (env_spec.md 8.2) ---------------------------------
VEC_ROW = 0
VEC_COL = 1
VEC_BATTERY = 2
VEC_TIME_LEFT = 3
VEC_STATION_DROW = 4
VEC_STATION_DCOL = 5
VEC_STATION_DIST = 6
VEC_PENDING = 7


class Policy(ABC):
    """Base class for every acting policy (baseline or learned)."""

    name: str = "policy"

    def reset(self, seed: int | None = None) -> None:
        """Clear any per-episode internal state. Called once per episode."""

    @abstractmethod
    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        """Map ``{agent: obs}`` to ``{agent: action}``."""


# --- helpers reused by the baselines ---------------------------------------
def valid_actions(mask) -> list[int]:
    """Indices where the action mask is set."""
    m = np.asarray(mask).ravel()
    return [i for i in range(m.shape[0]) if m[i]]


def masked_random(mask, rng: np.random.Generator) -> int:
    """Uniformly sample one valid action (mask is never all-False)."""
    choices = valid_actions(mask)
    return int(rng.choice(choices)) if choices else RECHARGE


def move_toward(drow: float, dcol: float, mask, rng: np.random.Generator) -> int | None:
    """Return a valid move action heading toward offset ``(drow, dcol)``.

    Tries the dominant axis first, then the other axis, then any valid move.
    Returns ``None`` if no move action is currently valid.
    """
    m = np.asarray(mask).ravel()
    want = []
    if abs(drow) >= abs(dcol):
        want = [_row_act(drow), _col_act(dcol)]
    else:
        want = [_col_act(dcol), _row_act(drow)]
    for a in want:
        if a is not None and m[a]:
            return a
    moves = [a for a in (NORTH, SOUTH, EAST, WEST) if m[a]]
    return int(rng.choice(moves)) if moves else None


def _row_act(drow: float):
    if drow < 0:
        return NORTH
    if drow > 0:
        return SOUTH
    return None


def _col_act(dcol: float):
    if dcol < 0:
        return WEST
    if dcol > 0:
        return EAST
    return None


def stalest_neighbor_move(local: np.ndarray, mask, rng: np.random.Generator) -> int | None:
    """Move toward the valid in-grid cell with the highest ``visit_age``.

    This is the obs-only exploration signal: channel 11 is 1 for never-visited
    cells and grows with staleness, so steering to its argmax spreads coverage.
    """
    K = local.shape[-1]
    center = K // 2
    visit = local[CH_VISIT_AGE]
    valid = local[CH_VALID]
    best, best_val = None, -1.0
    for r in range(K):
        for c in range(K):
            if (r == center and c == center) or valid[r, c] < 0.5:
                continue
            if visit[r, c] > best_val:
                best_val, best = visit[r, c], (r - center, c - center)
    if best is None:
        return None
    return move_toward(best[0], best[1], mask, rng)


def strongest_victim_move(local: np.ndarray, mask, rng: np.random.Generator):
    """Toward the visible victim cell with the highest confidence.

    Returns ``(action, on_victim)``. ``on_victim`` is True when the strongest
    victim candidate is the drone's own cell. ``action`` is ``None`` when no
    victim is visible or no move is possible.
    """
    K = local.shape[-1]
    center = K // 2
    vic = local[CH_VICTIM]
    best, best_val = None, 0.0
    for r in range(K):
        for c in range(K):
            if vic[r, c] > best_val:
                best_val, best = vic[r, c], (r, c)
    if best is None:
        return None, False
    if best == (center, center):
        return None, True
    return move_toward(best[0] - center, best[1] - center, mask, rng), False
