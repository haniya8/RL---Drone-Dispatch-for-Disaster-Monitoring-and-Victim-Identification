"""
Reward function 

Design principles
1. Primary objective — victim identification and reporting** gets the largest
   rewards. Speed matters: a fast-reporting bonus incentivises early detection
   and prompt delivery rather than hoarding detections.
2. Hazard situational awareness - provides secondary positive rewards.
   Dynamic hazards (fire, flood) earn smaller additional rewards for each
   re-report when the CC info has gone stale.
3. Coverage / exploration - earns a small per-cell reward that diminishes
   via 

"""
from __future__ import annotations

W: dict[str, float] = {
    "victim_reported": 10.0,
    "victim_reported_fast_bonus": 10.0,
    "fast_horizon": 30.0,
    "victim_detected": 1.5,
    "false_victim_reported": -3.0,
    "hazard_reported_new": 3.0,
    "hazard_reported_update": 1.5,
    "hazard_detected": 0.3,
    "new_cell": 0.08,
    "duplicate_cell": -0.03,
    "low_battery_return": 0.5,    
    "depleted": -15.0,
    "battery_spent": -0.01,
    "collision": -1.5,          
    "invalid_action": -0.2,     
}


def compute_reward(state, events: list) -> dict:

    rewards: dict[str, float] = {a: 0.0 for a in state.drones}

    for e in events:
        t = e["type"]

        if t == "VICTIM_REPORTED":
            agent = e["agent"]
            delay = e["delay"]
            r = W["victim_reported"]
            if delay < W["fast_horizon"]:
                speed_frac = 1.0 - delay / W["fast_horizon"]
                r += W["victim_reported_fast_bonus"] * speed_frac
            rewards[agent] += r
            
        elif t == "VICTIM_DETECTED":
            if not e["is_false_positive"]:
                rewards[e["agent"]] += W["victim_detected"] * float(e["confidence"])

        elif t == "FALSE_VICTIM_REPORTED":
            rewards[e["agent"]] += W["false_victim_reported"]

        elif t == "HAZARD_REPORTED":
            if e["is_update"]:
                rewards[e["agent"]] += W["hazard_reported_update"]
            else:
                rewards[e["agent"]] += W["hazard_reported_new"]

        elif t == "HAZARD_DETECTED":
            rewards[e["agent"]] += W["hazard_detected"]

        elif t == "NEW_AREA_COVERED":
            rewards[e["agent"]] += W["new_cell"] * int(e["n_cells"])

        elif t == "DUPLICATE_COVERAGE":
            rewards[e["agent"]] += W["duplicate_cell"] * int(e["n_cells"])

        elif t == "LOW_BATTERY_RETURN":
            rewards[e["agent"]] += W["low_battery_return"]

        elif t == "DEPLETED":
            rewards[e["agent"]] += W["depleted"]

        elif t == "COLLISION":             
            for a in e["agents"]:
                rewards[a] += W["collision"]

        elif t == "INVALID_ACTION":        
            rewards[e["agent"]] += W["invalid_action"]

    for agent, spent in state.battery_spent.items():
        rewards[agent] += W["battery_spent"] * float(spent)

    return rewards