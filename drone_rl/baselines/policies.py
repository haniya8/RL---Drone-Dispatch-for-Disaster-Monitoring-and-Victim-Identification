"""Hand-crafted baselines (Member 4, env_spec.md section 13).

All act from the observation dict only (no privileged state), so they are a
fair reference for the trained MAPPO policy. The proposal's four baselines are
``random``, ``coverage``, ``nearest`` and ``heuristic``; ``greedy`` is an extra.

1. ``RandomPolicy``            - random patrol: uniform over valid actions.
2. ``CoverageSweepPolicy``     - fixed coverage paths: one lawnmower lane band per drone.
3. ``NearestUnexploredPolicy`` - nearest-unexplored-area dispatch.
4. ``HeuristicPolicy``         - battery-aware rules: search, report, distance-aware return.
5. ``GreedyReporterPolicy``    - extra: report at once, recharge only when stranded-low.

Every baseline except ``random`` and ``greedy`` uses the same distance-aware
battery rule, so differences between them come from the search strategy.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import (EAST, MOVE_DELTAS, NORTH, RECHARGE, REPORT, SCAN,
                                SOUTH, WEST)
from drone_rl.baselines.base import (CH_VALID, CH_VISIT_AGE, VEC_BATTERY, VEC_ROW,
                                      BatteryManager, Policy, masked_random,
                                      move_toward, stalest_neighbor_move,
                                      strongest_victim_move)


def _neighbor_open(local, mask, act) -> bool:
    """True if ``act`` is a valid move whose target cell is inside the grid."""
    dr, dc = MOVE_DELTAS[act]
    c = local.shape[-1] // 2
    return bool(np.asarray(mask).ravel()[act]) and local[CH_VALID][c + dr, c + dc] >= 0.5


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
    """Fixed coverage paths: a boustrophedon ("lawnmower") sweep, one lane band per drone.

    Drone ``i`` of ``n`` owns the horizontal band of rows ``[i*H/n, (i+1)*H/n)``. It first
    flies into its band, then sweeps east and west, dropping down one sensing-width lane
    at each grid edge and reversing direction at the band ends. Because every drone has
    its own band, drones that start on the same station do not move in lockstep.
    The distance-aware battery rule and reporting interrupt the sweep.
    """

    name = "coverage"

    def __init__(self, seed: int = 0, margin: float = 4.0):
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self.battery = BatteryManager(margin)
        self.H = 16
        self.lane = 3
        self._heading: dict = {}
        self._vdir: dict = {}
        self._drop: dict = {}

    def configure(self, cfg) -> None:
        self.battery.configure(cfg)
        self.H = cfg.grid_h
        self.lane = 2 * cfg.sense_radius_passive + 1  # rows covered per pass

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)
        self.battery.reset()
        self._heading, self._vdir, self._drop = {}, {}, {}

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        n = len(observations)
        return {a: self._act_one(a, o, i, n)
                for i, (a, o) in enumerate(observations.items())}

    def _act_one(self, agent: str, o: dict, idx: int, n: int) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        vec, local = o["vec"], o["local"]
        c = local.shape[-1] // 2
        mv = self.battery.action(agent, vec, mask, self.rng)
        if mv is not None:
            return mv
        if mask[REPORT]:
            return REPORT

        row = int(round(float(vec[VEC_ROW]) * self.H))
        lo = int(round(idx * self.H / n))
        hi = max(int(round((idx + 1) * self.H / n)), lo + 1)
        if row < lo and mask[SOUTH]:        # fly into this drone's own band first
            return SOUTH
        if row >= hi and mask[NORTH]:
            return NORTH

        head = self._heading.setdefault(agent, EAST if idx % 2 == 0 else WEST)
        vdir = self._vdir.setdefault(agent, SOUTH)
        drop = self._drop.get(agent, 0)

        if drop == 0 and not _neighbor_open(local, mask, head):
            head = WEST if head == EAST else EAST        # grid edge: turn and drop a lane
            self._heading[agent] = head
            drop = self._drop[agent] = self.lane
        if drop > 0:
            nxt = row + (1 if vdir == SOUTH else -1)
            if lo <= nxt < hi and mask[vdir]:
                self._drop[agent] = drop - 1
                return vdir
            self._vdir[agent] = NORTH if vdir == SOUTH else SOUTH   # band end: reverse
            self._drop[agent] = 0
        if mask[head]:
            return head
        return masked_random(mask, self.rng)


class NearestUnexploredPolicy(Policy):
    """Nearest-unexplored-area dispatch.

    Each drone heads for the nearest cell in its window that has never been visited (or
    not for a long time, channel 11 at 1.0). With only a local window, "nearest" means
    nearest within that window. When the window is fully explored the drone keeps a
    persistent heading and turns when blocked, so it can leave explored ground.
    The drones are uncoordinated: that is the weakness this baseline represents.
    """

    name = "nearest"

    def __init__(self, seed: int = 0, margin: float = 4.0):
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self.battery = BatteryManager(margin)
        self._heading: dict = {}

    def configure(self, cfg) -> None:
        self.battery.configure(cfg)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)
        self.battery.reset()
        self._heading = {}

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        return {a: self._act_one(a, o) for a, o in observations.items()}

    def _act_one(self, agent: str, o: dict) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        local, vec = o["local"], o["vec"]
        mv = self.battery.action(agent, vec, mask, self.rng)
        if mv is not None:
            return mv
        if mask[REPORT]:
            return REPORT

        K = local.shape[-1]
        c = K // 2
        unexplored = [(r, q) for r in range(K) for q in range(K)
                      if not (r == c and q == c) and local[CH_VALID][r, q] >= 0.5
                      and local[CH_VISIT_AGE][r, q] >= 0.999]
        if unexplored:
            nearest = min(abs(r - c) + abs(q - c) for r, q in unexplored)
            ties = [t for t in unexplored if abs(t[0] - c) + abs(t[1] - c) == nearest]
            r, q = ties[int(self.rng.integers(len(ties)))]
            mv = move_toward(r - c, q - c, mask, self.rng)
            if mv is not None:
                return mv
        head = self._heading.get(agent)
        if head is None or not _neighbor_open(local, mask, head):
            options = [a for a in (NORTH, SOUTH, EAST, WEST) if _neighbor_open(local, mask, a)]
            if not options:
                return masked_random(mask, self.rng)
            head = int(self.rng.choice(options))
            self._heading[agent] = head
        return head


class HeuristicPolicy(Policy):
    """Battery-aware rule-based strategy: search, report, and distance-aware return.

    Order of preference per drone:
      1. battery cannot cover the trip home plus a margin -> go to a station and
         recharge to 90% (see ``BatteryManager``). This comes before reporting: a
         drone flying home through new ground finds something almost every step, and
         reporting each time would halve its speed and strand it,
      2. pending detections      -> REPORT (cheap, keeps delay low),
      3. visible victim          -> move onto it (SCAN once there),
      4. unexplored surroundings -> SCAN to widen the sensed footprint,
      5. otherwise               -> move toward the nearest stalest cell.
    """

    name = "heuristic"

    def __init__(self, seed: int = 0, margin: float = 4.0, scan_prob: float = 0.5):
        from drone_rl.baselines.base import CH_REPORTED
        self._seed = seed
        self.scan_prob = scan_prob
        self._CH_REPORTED = CH_REPORTED
        self.battery = BatteryManager(margin)
        self.rng = np.random.default_rng(seed)

    def configure(self, cfg) -> None:
        self.battery.configure(cfg)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self._seed if seed is None else seed)
        self.battery.reset()

    def act(self, observations: dict[str, dict]) -> dict[str, int]:
        return {a: self._act_one(a, o) for a, o in observations.items()}

    def _act_one(self, agent: str, o: dict) -> int:
        mask = np.asarray(o["action_mask"]).ravel()
        local, vec = o["local"], o["vec"]

        mv = self.battery.action(agent, vec, mask, self.rng)
        if mv is not None:
            return mv
        if mask[REPORT]:
            return REPORT

        mv, on_victim = strongest_victim_move(local, mask, self.rng)
        if on_victim and mask[SCAN]:
            return SCAN
        if mv is not None:
            return mv

        reported = local[self._CH_REPORTED]
        valid = local[CH_VALID]
        known_frac = (reported[valid > 0.5] > 0.5).mean() if valid.any() else 1.0
        if mask[SCAN] and known_frac < 0.5 and self.rng.random() < self.scan_prob:
            return SCAN

        mv = stalest_neighbor_move(local, mask, self.rng)
        if mv is not None:
            return mv
        return masked_random(mask, self.rng)


#: registry for the eval runner / CLI
BASELINES = {
    RandomPolicy.name: RandomPolicy,
    GreedyReporterPolicy.name: GreedyReporterPolicy,
    CoverageSweepPolicy.name: CoverageSweepPolicy,
    NearestUnexploredPolicy.name: NearestUnexploredPolicy,
    HeuristicPolicy.name: HeuristicPolicy,
}


def make_baseline(name: str, **kw) -> Policy:
    """Instantiate a baseline by name (``random``/``greedy``/``coverage``/``nearest``/``heuristic``)."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choices: {sorted(BASELINES)}")
    return BASELINES[name](**kw)
