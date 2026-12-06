"""
Reward function (env_spec.md section 9). Owner: Member 2.

Design principles
1. Primary objective: victim identification and reporting gets the largest rewards.
   Speed matters: a fast-reporting bonus rewards early detection and prompt delivery,
   and a late-detection penalty charges every step a victim stays undiscovered.
2. Hazard situational awareness is a secondary, deliberately small reward. There are many
   more hazard cells than victims (dozens of rubble / blocked-road cells per map), so
   per-cell hazard weights must stay small or the policy learns to farm hazard reports
   and ignore people. Dynamic hazards (fire, flood) earn a smaller reward for each
   re-report once the command-center information has gone stale.
3. Coverage / exploration earns a small per-cell reward, offset by the duplicate-coverage
   penalty so drones spread out.
4. Battery: a per-unit cost, a small bonus for returning to recharge while low, and a
   large penalty for depletion.
5. Coordination: collision and duplicate-coverage penalties.
6. Reporting delay: a small per-step cost for each detection a drone carries unreported,
   so detections are reported promptly instead of hoarded.

All weights live in the default table `W`. Experiments override single entries without
editing source:  EnvConfig(reward_weights={"duplicate_cell": 0.0}).  Unknown keys raise.
"""
from __future__ import annotations

from drone_rl.env.state import ACTIVE

# Default weights.
W: dict[str, float] = {
    # --- victims (primary objective) ---
    "victim_reported": 10.0,
    "victim_reported_fast_bonus": 10.0,
    "fast_horizon": 30.0,
    "victim_detected": 1.5,
    "false_victim_reported": -3.0,
    "late_detection": -0.02,  # per step, per still-undetected victim (shared by all agents)
    # --- hazards (secondary, small per cell) ---
    "hazard_reported_new": 0.3,
    "hazard_reported_update": 0.15,
    "hazard_detected": 0.02,
    # --- coverage ---
    "new_cell": 0.08,
    "duplicate_cell": -0.03,
    # --- battery ---
    "low_battery_return": 0.5,
    "depleted": -15.0,
    "battery_spent": -0.01,
    # --- coordination / reporting ---
    "collision": -1.5,
    "invalid_action": -0.2,
    "pending_delay": -0.01,  # per step, per unreported detection a drone is carrying
}


def get_weights(cfg=None) -> dict:
    """Default weights with `cfg.reward_weights` applied on top."""
    w = dict(W)
    over = getattr(cfg, "reward_weights", None) or {}
    unknown = set(over) - set(w)
    if unknown:
        raise KeyError(f"unknown reward weights: {sorted(unknown)}")
    w.update(over)
    return w


def compute_reward(state, events: list) -> dict:
    w = get_weights(getattr(state, "cfg", None))
    rewards: dict[str, float] = {a: 0.0 for a in state.drones}

    for e in events:
        t = e["type"]

        if t == "VICTIM_REPORTED":
            r = w["victim_reported"]
            if e["delay"] < w["fast_horizon"]:
                r += w["victim_reported_fast_bonus"] * (1.0 - e["delay"] / w["fast_horizon"])
            rewards[e["agent"]] += r

        elif t == "VICTIM_DETECTED":
            if not e["is_false_positive"]:
                rewards[e["agent"]] += w["victim_detected"] * float(e["confidence"])

        elif t == "FALSE_VICTIM_REPORTED":
            rewards[e["agent"]] += w["false_victim_reported"]

        elif t == "HAZARD_REPORTED":
            key = "hazard_reported_update" if e["is_update"] else "hazard_reported_new"
            rewards[e["agent"]] += w[key]

        elif t == "HAZARD_DETECTED":
            rewards[e["agent"]] += w["hazard_detected"]

        elif t == "NEW_AREA_COVERED":
            rewards[e["agent"]] += w["new_cell"] * int(e["n_cells"])

        elif t == "DUPLICATE_COVERAGE":
            rewards[e["agent"]] += w["duplicate_cell"] * int(e["n_cells"])

        elif t == "LOW_BATTERY_RETURN":
            rewards[e["agent"]] += w["low_battery_return"]

        elif t == "DEPLETED":
            rewards[e["agent"]] += w["depleted"]

        elif t == "COLLISION":
            for a in e["agents"]:
                rewards[a] += w["collision"]

        elif t == "INVALID_ACTION":
            rewards[e["agent"]] += w["invalid_action"]

    # per-step terms that do not come from a single event
    for agent, spent in state.battery_spent.items():
        rewards[agent] += w["battery_spent"] * float(spent)

    undetected = sum(1 for v in state.victims if v.detected_step is None)
    for agent, d in state.drones.items():
        rewards[agent] += w["late_detection"] * undetected
        if d.status == ACTIVE:
            rewards[agent] += w["pending_delay"] * len(d.pending)

    return rewards
