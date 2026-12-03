"""Reward function (env_spec.md section 9). Owner: Member 2.

Placeholder weights so training can start; Member 2 owns the real design.
Rewards are a pure function of the step's events (plus battery spent).
"""
from __future__ import annotations

W = {
    "victim_reported": 5.0,
    "victim_reported_fast_bonus": 5.0,  # scaled by max(0, 1 - delay / fast_horizon)
    "fast_horizon": 50.0,
    "victim_detected": 1.0,  # times confidence
    "false_victim_reported": -2.0,
    "hazard_reported": 2.0,
    "hazard_update": 1.0,
    "new_cell": 0.05,
    "duplicate_cell": -0.02,
    "collision": -1.0,
    "depleted": -10.0,
    "invalid": -0.1,
    "battery": -0.01,
}


def compute_reward(state, events) -> dict:
    r = {a: 0.0 for a in state.drones}
    for e in events:
        t = e["type"]
        if t == "VICTIM_REPORTED":
            bonus = max(0.0, 1.0 - e["delay"] / W["fast_horizon"])
            r[e["agent"]] += W["victim_reported"] + W["victim_reported_fast_bonus"] * bonus
        elif t == "VICTIM_DETECTED" and not e["is_false_positive"]:
            r[e["agent"]] += W["victim_detected"] * e["confidence"]
        elif t == "FALSE_VICTIM_REPORTED":
            r[e["agent"]] += W["false_victim_reported"]
        elif t == "HAZARD_REPORTED":
            r[e["agent"]] += W["hazard_update"] if e["is_update"] else W["hazard_reported"]
        elif t == "NEW_AREA_COVERED":
            r[e["agent"]] += W["new_cell"] * e["n_cells"]
        elif t == "DUPLICATE_COVERAGE":
            r[e["agent"]] += W["duplicate_cell"] * e["n_cells"]
        elif t == "COLLISION":
            for a in e["agents"]:
                r[a] += W["collision"]
        elif t == "DEPLETED":
            r[e["agent"]] += W["depleted"]
        elif t == "INVALID_ACTION":
            r[e["agent"]] += W["invalid"]
    for a, spent in state.battery_spent.items():
        r[a] += W["battery"] * spent
    return r
