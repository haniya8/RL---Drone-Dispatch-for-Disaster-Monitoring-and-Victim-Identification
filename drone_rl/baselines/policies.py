"""Four hand-crafted baselines (Member 4, env_spec.md section 13).

All act from the observation dict only (no privileged state), so they are a
fair reference for the trained MAPPO policy. Increasing order of sophistication:

1. ``RandomPolicy``        - uniform over valid actions.
2. ``GreedyReporterPolicy``- grab visible victims, REPORT at once, recharge late.
3. ``CoverageSweepPolicy`` - boustrophedon ("lawnmower") sweep of the grid.
4. ``HeuristicPolicy``     - battery-aware search + report + stale-cell steering.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import RECHARGE, REPORT, SCAN
from drone_rl.baselines.base import (VEC_BATTERY, VEC_STATION_DCOL,
                                      VEC_STATION_DROW, Policy, masked_random,
                                      move_toward, stalest_neighbor_move,
                                      strongest_victim_move)


class RandomPolicy(Policy):
    """Uniform random choice among currently valid actions."""

    name = "random"

    def __init__(self, seed: int = 0):
        self._seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        return {a: masked_random(o["action_mask"], self.rng)
                for a, o in observations.items()}


class GreedyReporterPolicy(Policy):
    """Report whenever possible; otherwise chase the nearest visible victim.

    Priority: REPORT > move onto a visible victim (SCAN when on it) > explore
    toward the stalest cell > recharge only when stranded-low on a station.
    """

    name = "greedy"

    def __init__(self, seed: int = 0, low_battery: float = 0.2):
        self._seed = seed
        self.low_battery = low_battery
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        out = {}
        for a, o in observations.items():
            out[a] = self._act_one(o)
        return out

    def _act_one(self, o: dict) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        local, vec = o["local"], o["vec"]
        if mask[REPORT]:
            return REPORT
        mv, on_victim = strongest_victim_move(local, mask, self.rng)
        if on_victim and mask[SCAN]:
            return SCAN
        if mv is not None:
            return mv
        if vec[VEC_BATTERY] < self.low_battery and mask[RECHARGE]:
            return RECHARGE
        mv = stalest_neighbor_move(local, mask, self.rng)
        if mv is not None:
            return mv
        return masked_random(mask, self.rng)


class CoverageSweepPolicy(Policy):
    """Systematic boustrophedon sweep, with report and recharge interrupts.

    Each drone sweeps along columns (east/west) and drops one row at the grid
    edge, using the normalized ``row/H, col/W`` in ``vec`` to know where the
    edges are. Drones start on offset headings so a team spreads out.
    """

    name = "coverage"

    def __init__(self, seed: int = 0, low_battery: float = 0.3,
                 edge: float = 0.08):
        from drone_rl.env.state import EAST, WEST, NORTH, SOUTH
        self._seed = seed
        self.low_battery = low_battery
        self.edge = edge
        self._E, self._W, self._N, self._S = EAST, WEST, NORTH, SOUTH
        self.rng = np.random.default_rng(seed)
        self._heading: dict[str, int] = {}

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)
        self._heading = {}

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        out = {}
        for i, (a, o) in enumerate(observations.items()):
            out[a] = self._act_one(a, o, i)
        return out

    def _act_one(self, agent: str, o: dict, idx: int) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        vec = o["vec"]
        # report pending work opportunistically
        if mask[REPORT]:
            return REPORT
        # battery safety: recharge on a station, else steer to one
        battery = vec[VEC_BATTERY]
        if mask[RECHARGE] and battery < 1.0:
            if battery < self.low_battery:
                return RECHARGE
        if battery < self.low_battery:
            mv = move_toward(vec[VEC_STATION_DROW], vec[VEC_STATION_DCOL],
                             mask, self.rng)
            if mv is not None:
                return mv
        # sweep: alternate east/west along a row, drop south at the edge
        head = self._heading.get(agent)
        if head is None:
            head = self._E if idx % 2 == 0 else self._W
        col = vec[1]  # col / W
        at_east_edge = col >= 1.0 - self.edge
        at_west_edge = col <= self.edge
        if head == self._E and at_east_edge:
            self._heading[agent] = self._W
            if mask[self._S]:
                return self._S
        elif head == self._W and at_west_edge:
            self._heading[agent] = self._E
            if mask[self._S]:
                return self._S
        self._heading[agent] = head
        if mask[head]:
            return head
        # blocked (low battery for that move): try the opposite, then anything
        other = self._W if head == self._E else self._E
        if mask[other]:
            self._heading[agent] = other
            return other
        return masked_random(mask, self.rng)


class HeuristicPolicy(Policy):
    """Strongest baseline: battery-aware search, report, and coverage steering.

    Order of preference per drone:
      1. critically low battery  -> head to / sit on a station and recharge,
      2. pending detections      -> REPORT,
      3. visible victim          -> move onto it (SCAN once there),
      4. unexplored surroundings -> SCAN to widen the sensed footprint,
      5. otherwise               -> move toward the stalest neighbouring cell.
    """

    name = "heuristic"

    def __init__(self, seed: int = 0, critical_battery: float = 0.2,
                 scan_prob: float = 0.5):
        from drone_rl.baselines.base import CH_REPORTED, CH_VALID
        self._seed = seed
        self.critical_battery = critical_battery
        self.scan_prob = scan_prob
        self._CH_REPORTED = CH_REPORTED
        self._CH_VALID = CH_VALID
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        return {a: self._act_one(o) for a, o in observations.items()}

    def _act_one(self, o: dict) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        local, vec = o["local"], o["vec"]
        battery = vec[VEC_BATTERY]

        # 1. battery safety
        if battery < self.critical_battery:
            if mask[RECHARGE]:
                return RECHARGE
            mv = move_toward(vec[VEC_STATION_DROW], vec[VEC_STATION_DCOL],
                             mask, self.rng)
            if mv is not None:
                return mv

        # 2. report pending work promptly (cheap, keeps delay low)
        if mask[REPORT]:
            return REPORT

        # 3. visible victims
        mv, on_victim = strongest_victim_move(local, mask, self.rng)
        if on_victim and mask[SCAN]:
            return SCAN
        if mv is not None:
            return mv

        # 4. widen the footprint when surroundings are largely unknown
        reported = local[self._CH_REPORTED]
        valid = local[self._CH_VALID]
        known_frac = (reported[valid > 0.5] > 0.5).mean() if valid.any() else 1.0
        if mask[SCAN] and known_frac < 0.5 and self.rng.random() < self.scan_prob:
            return SCAN

        # 5. explore toward the stalest cell
        mv = stalest_neighbor_move(local, mask, self.rng)
        if mv is not None:
            return mv
        return masked_random(mask, self.rng)


#: registry for the eval runner / CLI
BASELINES = {
    RandomPolicy.name: RandomPolicy,
    GreedyReporterPolicy.name: GreedyReporterPolicy,
    CoverageSweepPolicy.name: CoverageSweepPolicy,
    HeuristicPolicy.name: HeuristicPolicy,
}


def make_baseline(name: str, **kw) -> Policy:
    """Instantiate a baseline by name (``random``/``greedy``/``coverage``/``heuristic``)."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choices: {sorted(BASELINES)}")
    return BASELINES[name](**kw)
