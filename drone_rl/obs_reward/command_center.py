"""Command-center reporting module (env_spec.md section 6). Owner: Member 2.

Tracks what has been reported, timestamps, and report delay.
"""
from __future__ import annotations

import numpy as np

from drone_rl.env.state import KINDS

_DYNAMIC = ("fire", "flood")


class CommandCenter:
    def __init__(self, H: int, W: int):
        self.known = {k: np.zeros((H, W), np.float32) for k in KINDS}
        self.last_report = {k: np.full((H, W), -1, np.int32) for k in KINDS}

    def known_any(self) -> np.ndarray:
        out = np.zeros_like(self.known["victim"], dtype=bool)
        for k in KINDS:
            out |= self.known[k] > 0
        return out

    def last_report_any(self) -> np.ndarray:
        out = np.full_like(self.last_report["victim"], -1)
        for k in KINDS:
            out = np.maximum(out, self.last_report[k])
        return out

    def is_new_detection(self, kind, cell, victim_id, step, refresh_age, victims) -> bool:
        """Should a fresh detection be queued for reporting?"""
        if kind == "victim":
            if victim_id is not None:
                return victims[victim_id].reported_step is None
            return self.known["victim"][cell] == 0
        if self.known[kind][cell] == 0:
            return True
        if kind in _DYNAMIC:
            return step - self.last_report[kind][cell] >= refresh_age
        return False

    def receive(self, reports, step: int, agent: str, state) -> list:
        events = []
        for d in reports:
            i, j = d.cell
            if d.kind == "victim":
                if d.victim_id is None:
                    events.append({"type": "FALSE_VICTIM_REPORTED", "agent": agent})
                else:
                    v = state.victims[d.victim_id]
                    if v.reported_step is not None:
                        continue
                    v.reported_step = step
                    events.append({"type": "VICTIM_REPORTED", "agent": agent,
                                   "victim_id": v.id, "delay": step - d.detect_step})
            else:
                was_known = self.known[d.kind][i, j] > 0
                if was_known and d.kind not in _DYNAMIC:
                    continue
                events.append({"type": "HAZARD_REPORTED", "agent": agent, "kind": d.kind,
                               "cell": d.cell, "delay": step - d.detect_step,
                               "is_update": bool(was_known)})
            self.known[d.kind][i, j] = d.confidence
            self.last_report[d.kind][i, j] = step
        return events
