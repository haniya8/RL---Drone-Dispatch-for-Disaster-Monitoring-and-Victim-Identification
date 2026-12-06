"""
Command-center 

Tracks what has been reported, timestamps, and report delay.

  - Victim detection/reporting with per-victim delay accounting
  - Static hazard tracking (blocked_road, rubble): reported once, never refreshed
  - Dynamic hazard tracking (fire, flood): with staleness / refresh logic
  - Provide summary statistics for metrics (Member 4 eval module consumes these)

"""
from __future__ import annotations

from typing import Optional

import numpy as np

from drone_rl.env.state import KINDS

_DYNAMIC = ("fire", "flood")
_STATIC = ("blocked_road", "rubble")


class CommandCenter:

    def __init__(self, H: int, W: int, refresh_age: int = 20) -> None:
        self._H = H
        self._W = W
        self.refresh_age = refresh_age

        self.known: dict[str, np.ndarray] = {
            k: np.zeros((H, W), np.float32) for k in KINDS
        }

        self.last_report: dict[str, np.ndarray] = {
            k: np.full((H, W), -1, np.int32) for k in KINDS
        }

        self.first_detect: dict[str, np.ndarray] = {
            k: np.full((H, W), -1, np.int32) for k in KINDS
        }

        self._victim_first_detect: dict[int, int] = {}
        self._victim_report_step: dict[int, int] = {}
        self._victim_delays: list[int] = []
        self._hazard_reports: list[tuple[str, bool, int]] = []
        self.false_positives_reported: int = 0


    def known_any(self) -> np.ndarray:
        out = np.zeros((self._H, self._W), dtype=bool)
        for k in KINDS:
            out |= self.known[k] > 0
        return out

    def last_report_any(self) -> np.ndarray:
        out = np.full((self._H, self._W), -1, np.int32)
        for k in KINDS:
            out = np.maximum(out, self.last_report[k])
        return out

    def is_new_detection(self, kind: str, cell: tuple, victim_id: Optional[int],step: int, refresh_age: int, victims: list) -> bool:
       
        i, j = cell
        if kind == "victim":
            if victim_id is not None:
                return victims[victim_id].reported_step is None
            return self.known["victim"][i, j] == 0

        if kind in _STATIC:
            return self.known[kind][i, j] == 0

        if self.known[kind][i, j] == 0:
            return True  
        last = int(self.last_report[kind][i, j])
        return step - last >= refresh_age


    def receive(self, reports: list, step: int, agent: str, state) -> list:
        events = []

        for det in reports:
            i, j = det.cell

            if det.kind == "victim":
                if det.victim_id is None:
                    self.false_positives_reported += 1
                    events.append(
                        {"type": "FALSE_VICTIM_REPORTED", "agent": agent}
                    )
                    self.known["victim"][i, j] = max(
                        self.known["victim"][i, j], det.confidence
                    )
                    self.last_report["victim"][i, j] = step
                else:
                    victim = state.victims[det.victim_id]
                    if victim.reported_step is not None:
                        continue  
                    victim.reported_step = step
                    self._victim_report_step[victim.id] = step
                    delay = step - det.detect_step
                    self._victim_delays.append(delay)
                    events.append(
                        {
                            "type": "VICTIM_REPORTED",
                            "agent": agent,
                            "victim_id": victim.id,
                            "delay": delay,
                        }
                    )
                    self.known["victim"][i, j] = max(
                        self.known["victim"][i, j], det.confidence
                    )
                    self.last_report["victim"][i, j] = step

                continue  

            was_known = self.known[det.kind][i, j] > 0

            if was_known and det.kind in _STATIC:
                continue

            is_update = bool(was_known)
            delay = step - det.detect_step
            self._hazard_reports.append((det.kind, is_update, delay))

            if self.first_detect[det.kind][i, j] < 0:
                self.first_detect[det.kind][i, j] = det.detect_step

            events.append(
                {
                    "type": "HAZARD_REPORTED",
                    "agent": agent,
                    "kind": det.kind,
                    "cell": det.cell,
                    "delay": delay,
                    "is_update": is_update,
                }
            )
            self.known[det.kind][i, j] = det.confidence
            self.last_report[det.kind][i, j] = step

        return events


    def coverage_fraction(self) -> float:
        return float(self.known_any().mean())

    def unreported_victim_count(self, victims: list) -> int:
        return sum(1 for v in victims if v.reported_step is None)

    def mean_victim_report_delay(self) -> float:
        if not self._victim_delays:
            return float("nan")
        return float(np.mean(self._victim_delays))

    def _stale_count(self, current_step: int, refresh_age: int) -> int:
        total = 0
        for kind in _DYNAMIC:
            known_mask = self.known[kind] > 0
            ages = current_step - self.last_report[kind]
            total += int(((ages >= refresh_age) & known_mask).sum())
        return total

    def stale_dynamic_cell_count(self, state, current_step: int) -> int:
        return self._stale_count(current_step, state.cfg.refresh_age)

    def hazard_report_counts(self) -> dict:
        counts: dict[str, dict] = {
            k: {"new": 0, "update": 0} for k in KINDS if k != "victim"
        }
        for kind, is_update, _ in self._hazard_reports:
            if kind in counts:
                key = "update" if is_update else "new"
                counts[kind][key] += 1
        return counts

    def summary(self, victims: list, current_step: int) -> dict:
        n_reported = sum(1 for v in victims if v.reported_step is not None)
        return {
            "cc/victims_reported": n_reported,
            "cc/victims_total": len(victims),
            "cc/victim_report_rate": n_reported / max(len(victims), 1),
            "cc/mean_victim_delay": self.mean_victim_report_delay(),
            "cc/false_positives": self.false_positives_reported,
            "cc/coverage_fraction": self.coverage_fraction(),
            "cc/total_hazard_reports": len(self._hazard_reports),
            "cc/stale_dynamic_cells": self._stale_count(current_step, self.refresh_age),
        }
