"""Episode metrics, computed from events + command-center summary (Member 4).

env_spec.md section 9 makes events the contract between the env and metrics, so
these functions never re-derive anything from raw state: they tally the event
stream and read the Member 2 command-center helpers (reports/report_part2.md
section 1.4). Pure functions of (finished env, event log) — no learning deps.
"""
from __future__ import annotations

import math

import numpy as np

# event-count keys that are always present (so tables have stable columns)
_EVENT_KEYS = [
    "new_area_covered", "duplicate_coverage", "victim_detected",
    "false_victim_detected", "victim_reported", "false_victim_reported",
    "hazard_detected", "hazard_reported", "hazard_reported_update",
    "collision", "depleted", "invalid_action", "recharged",
]


def episode_metrics(env, event_log: list, steps: int,
                    ep_return: float | None = None) -> dict:
    """Summarize one finished episode.

    ``env`` is the env after the episode (its ``state_obj`` holds the command
    center and victims). ``event_log`` is the concatenation of every step's
    ``infos[agent]["events"]``. ``steps`` is the number of ``env.step`` calls.
    """
    s = env.state_obj
    cc = s.cc
    m: dict[str, float] = {}

    # --- command-center ground truth (Member 2 helpers) --------------------
    cc_sum = cc.summary(s.victims, s.t)
    m["victims_total"] = float(cc_sum["cc/victims_total"])
    m["victims_reported"] = float(cc_sum["cc/victims_reported"])
    m["victim_report_rate"] = float(cc_sum["cc/victim_report_rate"])
    m["mean_victim_delay"] = float(cc_sum["cc/mean_victim_delay"])
    m["false_positives_reported"] = float(cc_sum["cc/false_positives"])
    # Area covered = fraction of cells any drone has sensed. (The command center's own
    # figure counts only cells with a *report* on them, which is a different quantity.)
    m["coverage_fraction"] = float((s.visit_step >= 0).mean())
    m["reported_fraction"] = float(cc_sum["cc/coverage_fraction"])
    m["victims_detected"] = float(sum(v.detected_step is not None for v in s.victims))
    first = [v.reported_step for v in s.victims if v.reported_step is not None]
    # censored at the time limit when no victim was reported, so it can be averaged
    m["time_to_first_victim_report"] = float(min(first)) if first else float(s.cfg.max_steps)
    m["total_hazard_reports"] = float(cc_sum["cc/total_hazard_reports"])
    m["stale_dynamic_cells"] = float(cc.stale_dynamic_cell_count(s, s.t))

    # --- event tallies -----------------------------------------------------
    counts = {k: 0 for k in _EVENT_KEYS}
    new_cells = dup_cells = 0
    for e in event_log:
        t = e.get("type")
        if t == "NEW_AREA_COVERED":
            counts["new_area_covered"] += 1
            new_cells += int(e.get("n_cells", 0))
        elif t == "DUPLICATE_COVERAGE":
            counts["duplicate_coverage"] += 1
            dup_cells += int(e.get("n_cells", 0))
        elif t == "VICTIM_DETECTED":
            # detection *events*: a victim seen by k drones counts k times (see victims_detected)
            if e.get("is_false_positive"):
                counts["false_victim_detected"] += 1
            else:
                counts["victim_detected"] += 1
        elif t == "VICTIM_REPORTED":
            counts["victim_reported"] += 1
        elif t == "FALSE_VICTIM_REPORTED":
            counts["false_victim_reported"] += 1
        elif t == "HAZARD_DETECTED":
            counts["hazard_detected"] += 1
        elif t == "HAZARD_REPORTED":
            counts["hazard_reported"] += 1
            if e.get("is_update"):
                counts["hazard_reported_update"] += 1
        elif t == "COLLISION":
            counts["collision"] += 1
        elif t == "DEPLETED":
            counts["depleted"] += 1
        elif t == "INVALID_ACTION":
            counts["invalid_action"] += 1
        elif t == "RECHARGED":
            counts["recharged"] += 1
    for k, v in counts.items():
        m[k] = float(v)

    # --- hazard reporting delay and battery usage ---------------------------
    new_delays = [e["delay"] for e in event_log
                  if e.get("type") == "HAZARD_REPORTED" and not e.get("is_update")]
    m["mean_hazard_report_delay"] = float(np.mean(new_delays)) if new_delays else math.nan
    recharged = sum(float(e.get("amount", 0.0)) for e in event_log
                    if e.get("type") == "RECHARGED")
    m["battery_used"] = float(sum(s.cfg.battery_capacity - d.battery
                                  for d in s.drones.values()) + recharged)

    # --- derived efficiency signals ----------------------------------------
    m["new_cells"] = float(new_cells)
    m["duplicate_cells"] = float(dup_cells)
    total_cov = new_cells + dup_cells
    m["duplicate_ratio"] = float(dup_cells / total_cov) if total_cov else 0.0
    m["steps"] = float(steps)
    m["drones_depleted"] = float(counts["depleted"])
    if ep_return is not None:
        m["return"] = float(ep_return)
    return m


def _is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def aggregate(episodes: list[dict]) -> dict:
    """Mean / std / n across a list of per-episode metric dicts (nan-aware)."""
    if not episodes:
        return {}
    keys = [k for k in episodes[0] if _is_num(episodes[0][k])]
    out = {}
    for k in keys:
        vals = np.array([ep[k] for ep in episodes if k in ep], float)
        finite = vals[np.isfinite(vals)]
        out[k] = {
            "mean": float(finite.mean()) if finite.size else math.nan,
            "std": float(finite.std()) if finite.size else math.nan,
            "n": int(finite.size),
        }
    return out


def aggregate_flat(episodes: list[dict]) -> dict:
    """Flat ``{key_mean, key_std}`` view of :func:`aggregate`, for logging."""
    agg = aggregate(episodes)
    flat = {}
    for k, v in agg.items():
        flat[f"{k}_mean"] = v["mean"]
        flat[f"{k}_std"] = v["std"]
    return flat


def format_table(results: dict, keys: list[str] | None = None) -> str:
    """Render ``{policy_name: aggregate_dict}`` as a fixed-width text table."""
    names = list(results)
    if not names:
        return "(no results)"
    if keys is None:
        keys = ["victim_report_rate", "victims_detected", "time_to_first_victim_report",
                "mean_victim_delay", "coverage_fraction", "mean_hazard_report_delay",
                "duplicate_ratio", "battery_used", "false_positives_reported",
                "collision", "drones_depleted", "return"]
    keys = [k for k in keys if any(k in results[n] for n in names)]
    w = max(len(k) for k in keys) + 2
    head = "metric".ljust(w) + "".join(n.rjust(14) for n in names)
    lines = [head, "-" * len(head)]
    for k in keys:
        row = k.ljust(w)
        for n in names:
            cell = results[n].get(k)
            row += (f"{cell['mean']:.3f}" if cell else "-").rjust(14)
        lines.append(row)
    return "\n".join(lines)
