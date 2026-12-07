"""Cooperative drone monitoring environment (PettingZoo ParallelEnv).

Implements env_spec.md. Owner: Member 1. Hazard dynamics and sensing come from
Member 4, observation/mask/reward/command center from Member 2; they are
imported as modules so they can be swapped without touching this file.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from drone_rl.env.config import TRAIN_SEEDS, EnvConfig
from drone_rl.env.map_gen import generate_map
from drone_rl.env.state import (ACTIVE, DEPLETED, MOVE_DELTAS, N_ACTIONS,
                                RECHARGE, REPORT, SCAN, Drone, State, Victim)
from drone_rl.hazards import dynamics, sensing
from drone_rl.obs_reward import observation
from drone_rl.obs_reward.command_center import CommandCenter
from drone_rl.obs_reward.masking import action_mask, is_low_battery
from drone_rl.obs_reward.reward import compute_reward

N_STATE_MAPS = 8


def _pool_matrix(n: int, g: int) -> np.ndarray:
    P = np.zeros((g, n), np.float32)
    edges = np.linspace(0, n, g + 1)
    for i in range(g):
        a = min(int(np.floor(edges[i])), n - 1)
        b = min(max(int(np.ceil(edges[i + 1])), a + 1), n)
        P[i, a:b] = 1.0 / (b - a)
    return P


class DroneEnv(ParallelEnv):
    metadata = {"name": "drone_monitoring_v0", "render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.cfg.validate()
        c = self.cfg
        self.possible_agents = [f"drone_{i}" for i in range(c.n_drones)]
        self.agents = []
        self._seed_rng = np.random.default_rng(c.seed)
        self._Pr = _pool_matrix(c.grid_h, c.state_grid)
        self._Pc = _pool_matrix(c.grid_w, c.state_grid)
        self.state_obj: State | None = None
        self.trajectory = []

        shape = observation.local_shape(c)
        self._obs_space = spaces.Dict({
            "local": spaces.Box(0.0, 1.0, shape, np.float32),
            "vec": spaces.Box(-1.0, 1.0, (observation.N_VEC,), np.float32),
            "action_mask": spaces.MultiBinary(N_ACTIONS),
        })
        self._act_space = spaces.Discrete(N_ACTIONS)
        n_state = (observation.N_VEC + 1) * c.max_drones + 1 + N_STATE_MAPS * c.state_grid ** 2
        self._state_space = spaces.Box(-1.0, 1.0, (n_state,), np.float32)

    # ---- PettingZoo API ---------------------------------------------------
    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    @property
    def state_space(self):
        return self._state_space

    def reset(self, seed=None, options=None):
        c = self.cfg
        if seed is None:
            seed = int(self._seed_rng.integers(TRAIN_SEEDS[0], TRAIN_SEEDS[1] + 1))
        spec = generate_map(c, seed)
        H, W = c.grid_h, c.grid_w
        stations = np.zeros((H, W), bool)
        for s in spec.stations:
            stations[s] = True
        drones = {}
        for i, name in enumerate(self.possible_agents):
            drones[name] = Drone(name=name, pos=spec.stations[i % len(spec.stations)],
                                 battery=c.battery_capacity,
                                 seen=np.zeros((H, W), bool),
                                 last_sense_radius=c.sense_radius_passive)
        self.state_obj = State(
            cfg=c, rng=np.random.default_rng([int(seed), 1]), map_seed=int(seed),
            map_family=spec.family, t=0, terrain=spec.terrain, stations=stations,
            station_list=list(spec.stations), fire=spec.fire.copy(), flood=spec.flood.copy(),
            victims=[Victim(i, p) for i, p in enumerate(spec.victims)], drones=drones,
            visit_step=np.full((H, W), -1, np.int32), visit_agent=np.full((H, W), -1, np.int32),
            cc=CommandCenter(H, W, c.refresh_age), events=[], battery_spent={a: 0.0 for a in drones},
            burned=np.zeros((H, W), bool), elevation=spec.elevation, wind=spec.wind)
        self.agents = list(self.possible_agents)
        self.trajectory = []
        # initial sensing so drones start with a view of their surroundings
        events = []
        self.state_obj.events = events
        self._sense_phase(set(), events)
        self._record()
        obs = {a: observation.build_obs(self.state_obj, a) for a in self.agents}
        return obs, {a: {"events": events} for a in self.agents}

    def step(self, actions):
        s, c = self.state_obj, self.cfg
        events = []
        s.events = events
        masks = {a: action_mask(s, a) for a in self.possible_agents}
        spent = {a: 0.0 for a in self.possible_agents}
        scanning, reporting = set(), set()

        # 1-2. validate and apply actions
        for a in self.possible_agents:
            d = s.drones[a]
            if d.status == DEPLETED:
                continue
            if a not in actions:
                act = None
            else:
                act = int(actions[a])
            if act is not None and not (0 <= act < N_ACTIONS and masks[a][act]):
                events.append({"type": "INVALID_ACTION", "agent": a, "action": act})
                act = None
            cost = 0.0
            if act is None:
                cost = c.idle_cost
            elif act in MOVE_DELTAS:
                dr, dc = MOVE_DELTAS[act]
                nr, nc = d.pos[0] + dr, d.pos[1] + dc
                if 0 <= nr < c.grid_h and 0 <= nc < c.grid_w:
                    d.pos = (nr, nc)
                cost = c.move_cost
            elif act == SCAN:
                scanning.add(a)
                cost = c.scan_cost
            elif act == REPORT:
                reporting.add(a)
                cost = c.report_cost
            elif act == RECHARGE:
                if s.stations[d.pos] and d.battery < c.battery_capacity:
                    if is_low_battery(s, a):
                        events.append({"type": "LOW_BATTERY_RETURN", "agent": a})
                    gain = min(c.recharge_rate, c.battery_capacity - d.battery)
                    d.battery += gain
                    events.append({"type": "RECHARGED", "agent": a, "amount": float(gain)})
                else:
                    cost = c.idle_cost
            before = d.battery
            d.battery = max(0.0, d.battery - cost)
            spent[a] = before - d.battery
        s.battery_spent = spent

        # 3. depletion
        for a in self.possible_agents:
            d = s.drones[a]
            if d.status == ACTIVE and d.battery <= 1e-9 and not s.stations[d.pos]:
                d.status = DEPLETED
                d.pending = []
                reporting.discard(a)
                events.append({"type": "DEPLETED", "agent": a})

        # 4. sensing, coverage, detections
        self._sense_phase(scanning, events)

        # 5. reporting
        for a in self.possible_agents:
            d = s.drones[a]
            if a in reporting and d.status == ACTIVE and d.pending:
                events.extend(s.cc.receive(d.pending, s.t, a, s))
                d.pending = []

        # 6. collisions
        by_cell = {}
        for a in self.possible_agents:
            if s.drones[a].status == ACTIVE:
                by_cell.setdefault(s.drones[a].pos, []).append(a)
        for cell, ags in by_cell.items():
            if len(ags) > 1:
                events.append({"type": "COLLISION", "cell": cell, "agents": ags})

        # 7. hazards advance
        dynamics.step(s)

        # 8. rewards
        rewards = compute_reward(s, events)

        # 9. time and termination
        s.t += 1
        all_depleted = all(d.status == DEPLETED for d in s.drones.values())
        all_reported = c.end_when_all_reported and all(v.reported_step is not None for v in s.victims)
        terminated = all_depleted or all_reported
        truncated = s.t >= c.max_steps and not terminated
        if all_depleted and not all_reported and c.early_end_penalty > 0:
            # charge for the steps the team could not fly, split across drones
            share = c.early_end_penalty * max(c.max_steps - s.t, 0) / len(self.possible_agents)
            for a in self.possible_agents:
                rewards[a] -= share
        if terminated or truncated:
            reason = "all_depleted" if all_depleted else "all_reported" if all_reported else "time_limit"
            events.append({"type": "EPISODE_END", "reason": reason})

        # 10. observations
        self._record()
        obs = {a: observation.build_obs(s, a) for a in self.possible_agents}
        terms = {a: bool(terminated) for a in self.possible_agents}
        truncs = {a: bool(truncated) for a in self.possible_agents}
        infos = {a: {"events": events} for a in self.possible_agents}
        rewards = {a: float(rewards[a]) for a in self.possible_agents}
        if terminated or truncated:
            self.agents = []
        return obs, rewards, terms, truncs, infos

    def state(self):
        s, c = self.state_obj, self.cfg
        feats = np.zeros((c.max_drones, observation.N_VEC + 1), np.float32)
        for i, a in enumerate(self.possible_agents):
            feats[i, 0] = 1.0 if s.drones[a].status == ACTIVE else 0.0
            feats[i, 1:] = observation.build_obs(s, a)["vec"]
        rep = np.array([v.reported_step is not None for v in s.victims], bool)
        vic_unrep = np.zeros_like(s.fire, np.float32)
        vic_rep = np.zeros_like(s.fire, np.float32)
        for v, r in zip(s.victims, rep):
            (vic_rep if r else vic_unrep)[v.pos] = 1.0
        maps = np.stack([
            (s.visit_step >= 0), s.fire, s.flood, s.terrain == 2, s.terrain == 1,
            vic_unrep > 0, vic_rep > 0, s.stations,
        ]).astype(np.float32)
        pooled = np.einsum("gh,mhw,kw->mgk", self._Pr, maps, self._Pc)
        out = np.concatenate([feats.ravel(),
                              np.array([(c.max_steps - s.t) / c.max_steps], np.float32),
                              pooled.ravel()]).astype(np.float32)
        return np.clip(out, -1.0, 1.0)

    # ---- helpers ----------------------------------------------------------
    def _sense_phase(self, scanning, events):
        s, c = self.state_obj, self.cfg
        order = s.rng.permutation(len(self.possible_agents))
        for idx in order:
            a = self.possible_agents[int(idx)]
            d = s.drones[a]
            if d.status != ACTIVE:
                continue
            scan = a in scanning
            r = c.sense_radius_scan if scan else c.sense_radius_passive
            d.last_sense_radius = r
            r0, c0 = d.pos
            ra, rb = max(0, r0 - r), min(c.grid_h, r0 + r + 1)
            ca, cb = max(0, c0 - r), min(c.grid_w, c0 + r + 1)
            # coverage events
            vs = s.visit_step[ra:rb, ca:cb]
            va = s.visit_agent[ra:rb, ca:cb]
            me = self.possible_agents.index(a)
            n_new = int((vs < 0).sum())
            recent = (vs >= 0) & (s.t - vs <= c.dup_window)
            n_dup = int((recent & ((va != me) | (s.t - vs > 1))).sum())
            if n_new:
                events.append({"type": "NEW_AREA_COVERED", "agent": a, "n_cells": n_new})
            if n_dup:
                events.append({"type": "DUPLICATE_COVERAGE", "agent": a, "n_cells": n_dup})
            s.visit_step[ra:rb, ca:cb] = s.t
            s.visit_agent[ra:rb, ca:cb] = me
            d.seen[ra:rb, ca:cb] = True
            # detections
            for det in sensing.detect(s, a, scan):
                if any(p.kind == det.kind and p.cell == det.cell for p in d.pending):
                    continue
                if not s.cc.is_new_detection(det.kind, det.cell, det.victim_id, s.t,
                                             c.refresh_age, s.victims):
                    continue
                d.pending.append(det)
                if det.kind == "victim":
                    if det.victim_id is not None and s.victims[det.victim_id].detected_step is None:
                        s.victims[det.victim_id].detected_step = s.t
                    events.append({"type": "VICTIM_DETECTED", "agent": a,
                                   "victim_id": det.victim_id, "confidence": det.confidence,
                                   "is_false_positive": det.victim_id is None})
                else:
                    events.append({"type": "HAZARD_DETECTED", "agent": a,
                                   "kind": det.kind, "cell": det.cell})

    def _record(self):
        if not self.cfg.record:
            return
        s = self.state_obj
        self.trajectory.append({
            "t": s.t,
            "pos": {a: d.pos for a, d in s.drones.items()},
            "battery": {a: d.battery for a, d in s.drones.items()},
            "status": {a: d.status for a, d in s.drones.items()},
            "fire": s.fire.copy(), "flood": s.flood.copy(),
            "reported": [v.reported_step is not None for v in s.victims],
        })
