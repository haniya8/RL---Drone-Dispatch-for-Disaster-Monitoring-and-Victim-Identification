# Part 2 Design Report — Member 2
**Files:** `drone_rl/obs_reward/command_center.py`, `masking.py`, `observation.py`, `reward.py`  
**Spec reference:** `env_spec.md` §3.1, §6, §7, §8, §9  
**Status:** Complete. Tests: `tests/test_part2.py` and `tests/test_member2_fixes.py` (run `python -m pytest tests -q`).

---

## 1. Command Center (`command_center.py`)

### 1.1 Hazard classification

Hazards are split into two categories with different reporting semantics:

| Category | Kinds | Rule |
|---|---|---|
| **Static** | `blocked_road`, `rubble` | Reported once. Subsequent detections of a known cell are silently dropped. The CC timestamp for that cell is frozen at the first report step. |
| **Dynamic** | `fire`, `flood` | First report always accepted. Re-reports accepted only when the existing record is **stale**, i.e. `current_step − last_report_step ≥ refresh_age` (config default: 20). |

This distinction is enforced in both `is_new_detection()` (queuing gate) and `receive()` (delivery gate).

### 1.2 Module invariants

- `known[kind][r, c] == 0` ↔ the CC has no knowledge of that cell for that kind.
- `last_report[kind][r, c] == -1` ↔ that cell has never been reported.
- `victim.reported_step` is written **only inside `receive()`**, never anywhere else in the codebase. This is the single source of truth for the reporting lifecycle.
- False-positive victim reports are still stored in `known["victim"]` at the reported location with the detection confidence. This keeps the `known_any()` mask accurate and lets the visit-age observation channel work correctly.

### 1.3 `is_new_detection()` decision table

| `kind` | `victim_id` | Condition for returning `True` |
|---|---|---|
| `victim` | non-None | `victims[victim_id].reported_step is None` |
| `victim` | None (FP) | `known["victim"][cell] == 0` |
| `blocked_road` / `rubble` | — | `known[kind][cell] == 0` |
| `fire` / `flood` | — | `known[kind][cell] == 0` OR `step − last_report[kind][cell] ≥ refresh_age` |

### 1.4 Metric helpers (consumed by Member 4's eval module)

| Method | Returns |
|---|---|
| `known_any()` | `bool[H×W]` — any reported knowledge |
| `last_report_any()` | `int32[H×W]` — most recent report step, −1 if none |
| `coverage_fraction()` | `float` — fraction of grid cells the CC knows anything about |
| `unreported_victim_count(victims)` | `int` — victims not yet reported |
| `mean_victim_report_delay()` | `float` — mean detect→report delay across reported victims; `nan` if none reported |
| `stale_dynamic_cell_count(state, step)` | `int` — dynamic-hazard cells with info older than `refresh_age` |
| `hazard_report_counts()` | `dict[kind → {new, update}]` — report breakdown per hazard kind |
| `summary(victims, step)` | flat `dict` with `cc/` prefixed keys for logging |

`summary()` keys: `cc/victims_reported`, `cc/victims_total`, `cc/victim_report_rate`, `cc/mean_victim_delay`, `cc/false_positives`, `cc/coverage_fraction`, `cc/total_hazard_reports`, `cc/stale_dynamic_cells`.

---

## 2. Action Masking (`masking.py`)

### 2.1 Mask rules

| Index | Action | Valid when |
|---|---|---|
| 0–3 | NORTH / SOUTH / EAST / WEST | `battery ≥ move_cost` |
| 4 | SCAN | `battery ≥ scan_cost` |
| 5 | REPORT | `len(pending) > 0` AND `battery ≥ report_cost` |
| 6 | RECHARGE | on a station cell AND `battery < battery_capacity` |

**Depleted drone:** only slot 6 is True (functions as an idle no-op).

**Fallback:** if none of the above conditions is met, slot 6 is forced True to guarantee the mask is never all-False. Masked sampling must never raise an error.

**Off-grid moves are not masked.** A move off the boundary is a no-op that still costs battery. The agent is expected to learn to avoid this via the battery-efficiency penalty in the reward function.

### 2.2 Low-battery threshold (`cfg.low_battery_frac`, default 0.25)

A drone is "low battery" when `battery <= low_battery_frac x battery_capacity`. The threshold is a
config key in `EnvConfig`, so it can be changed in a YAML file or a config call with no code
change. `is_low_battery(state, agent)` in `masking.py` is the helper; it is used for:
- `LOW_BATTERY_RETURN` event emission in `drone_env.py` (see section 4.3), and
- tests and training code that need the flag.

---

## 3. Observation Builder (`observation.py`)

### 3.1 Shape contract

```
local:        float32[12, K, K]   K = 2 × obs_radius + 1  (default K = 7)
vec:          float32[8]
action_mask:  int8[7]
```

**Shape does not depend on grid size or number of drones.** The same actor network can be evaluated on any config without modification. This is the core requirement for curriculum and generalisation.

### 3.2 Local channels (C = 12)

| Ch | Name | Value range | Notes |
|---|---|---|---|
| 0 | `valid` | {0, 1} | 1 inside the grid, 0 for zero-padded border cells |
| 1 | `terrain_open` | {0, 1} | OPEN terrain, only if sensed or CC-reported |
| 2 | `terrain_blocked` | {0, 1} | BLOCKED_ROAD terrain, only if sensed or CC-reported |
| 3 | `terrain_rubble` | {0, 1} | RUBBLE terrain, only if sensed or CC-reported |
| 4 | `station` | {0, 1} | Charging station locations — globally known from step 0 |
| 5 | `fire_seen` | {0, 1} | Fire visible within the current sensing footprint |
| 6 | `flood_seen` | {0, 1} | Flood visible within the current sensing footprint |
| 7 | `victim_seen` | [0, 1] | Max detection confidence across pending victim detections at that cell |
| 8 | `other_drones` | [0, 1] | Count of other ACTIVE drones at the cell, clamped to 1 |
| 9 | `reported_any` | {0, 1} | CC holds any information about this cell |
| 10 | `info_age` | [0, 1] | `min((t − last_report) / age_norm, 1)`, 0 if never reported |
| 11 | `visit_age` | [0, 1] | `min((t − visit_step) / age_norm, 1)`, 1 if never visited |

Channels 2 and 3 (blocked-road and rubble) implement the **partial-observability terrain model**: both are always zero until `d.seen[cell] OR cc.known_any()[cell]` is true for that cell, after which they remain set permanently (static terrain never changes).

Fire and flood (channels 5–6) show only the **current sensing footprint**, not the full CC knowledge. The agent infers wider hazard knowledge from channels 9–10 (`reported_any` / `info_age`).

### 3.3 Vec features (V = 8)

| Idx | Feature | Formula |
|---|---|---|
| 0 | Row position | `row / H` |
| 1 | Col position | `col / W` |
| 2 | Battery fraction | `battery / battery_capacity` |
| 3 | Time remaining | `(max_steps − t) / max_steps` |
| 4 | Direction to station (row) | `Δrow / L1_dist` |
| 5 | Direction to station (col) | `Δcol / L1_dist` |
| 6 | Distance to station | `L1_dist / (H + W)` |
| 7 | Pending queue fullness | `min(len(pending), 5) / 5` |

Direction is computed toward the **nearest** station (Manhattan distance). When a drone is already on a station the L1 distance is floored at 1 to avoid division by zero.

### 3.4 Information model

- **Stations:** globally known at all times (channel 4 always correct).
- **Terrain (blocked, rubble):** unknown until this drone has sensed the cell or the CC has a report covering it. `vis_terrain = d.seen | cc.known_any()`.
- **Hazard positions (fire, flood):** locally visible now in channels 5–6; CC-reported age in channels 9–10.
- **Other drones:** real-time positions only (channel 8). No free peer-to-peer communication — coordination must emerge through CC reports and coverage channels.

---

## 4. Reward Function (`reward.py`)

### 4.1 Design principles

1. **Victim reporting is the primary objective** and receives the highest weight. Speed is
   incentivised twice: a time-decaying bonus on the report, and a `late_detection` penalty that
   charges every step a victim stays undiscovered (shared by all drones).
2. **Hazard awareness is secondary and deliberately cheap per cell.** A map has far more hazard
   cells (dozens of rubble and blocked-road cells) than victims. An earlier version paid 3.0 per
   new hazard report, which under a random policy gave about 256 reward per episode from hazards
   against about 58 from victims, so a policy could do better by farming hazard reports than by
   finding people. Hazards now pay 0.3 per new cell and 0.15 per refresh, about 25 per episode
   against about 58 for victims.
3. **Exploration** earns a small per-cell reward, offset by the duplicate-coverage penalty so
   drones spread out without penalising normal sequential flight.
4. **Battery safety** uses a small bonus for returning to recharge while low, a per-unit battery
   cost, and a large penalty for running out away from a station.
5. **Coordination** is penalised via collisions and duplicate coverage.
6. **Reporting delay** is penalised by `pending_delay`: a small per-step cost for each detection a
   drone carries without reporting, so detections are reported promptly instead of hoarded.

### 4.2 Weight table (defaults in `W`)

| Key | Value | Applies to |
|---|---|---|
| `victim_reported` | +10.0 | First confirmed delivery of a victim to the command center |
| `victim_reported_fast_bonus` | +10.0 (max) | Linearly decayed: `+10 x max(0, 1 - delay / 30)` |
| `fast_horizon` | 30 steps | Delay at which the speed bonus reaches zero |
| `victim_detected` | +1.5 x conf | Each true-positive detection added to pending |
| `false_victim_reported` | -3.0 | Each false-positive victim delivered to the command center |
| `late_detection` | -0.02 | Per step, per victim not yet detected (added to every drone) |
| `hazard_reported_new` | +0.3 | First report of an unknown hazard cell |
| `hazard_reported_update` | +0.15 | Refresh of a stale fire or flood cell |
| `hazard_detected` | +0.02 | Each hazard detection added to pending |
| `new_cell` | +0.08 | Per newly covered cell |
| `duplicate_cell` | -0.03 | Per duplicate-covered cell within `dup_window` |
| `low_battery_return` | +0.5 | Per recharge step while battery is at or below `low_battery_frac` |
| `depleted` | -15.0 | Per drone that exhausts its battery off a station |
| `battery_spent` | -0.01 | Per battery unit consumed this step |
| `collision` | -1.5 | Per drone involved in a same-cell collision |
| `invalid_action` | -0.2 | Per invalid action submitted (bypassing the mask) |
| `pending_delay` | -0.01 | Per step, per unreported detection carried by an active drone |

**Overriding weights.** The table above is the default. An experiment changes one entry without
editing source: `EnvConfig(reward_weights={"duplicate_cell": 0.0})`. Unknown keys raise
`KeyError`. This is how the reward-component ablations are run.

### 4.3 `LOW_BATTERY_RETURN` event

Reserved in `env_spec.md` section 9 and now active. It is emitted in `drone_env.py` when a drone
takes RECHARGE on a station with `is_low_battery` true. Its reward (+0.5) is intentionally small:
a drone would have to burn about 30 battery units flying to collect it, and the coverage rewards
for being out searching are larger, so draining the battery on purpose does not pay.

### 4.4 Events with no reward term

`RECHARGED`, `EPISODE_END`, and `LOW_BATTERY_RETURN` below the threshold produce no reward.
`HAZARD_DETECTED` does pay, but only +0.02. `compute_reward` ignores unknown event types
silently, so adding events to `env_spec.md` needs no change here unless a reward term is wanted.

### 4.5 Expected reward scale (small config, measured)

Measured with a uniformly random masked policy on the small config (16x16, 3 drones, 8 victims,
200 steps), 30 seeds, team return summed over drones:

| Quantity | Value |
|---|---|
| Mean team return per episode | about +5 (range about -82 to +96) |
| Victims reported per episode | about 3.3 of 8 |
| Reward from victims (reported + detected) | about 58 |
| Reward from hazards (reported + detected) | about 25 |

A trained policy should raise victims reported toward 8 and cut `depleted` and `late_detection`
losses. The upper bound from victims alone is 8 x 20 = 160 plus detection rewards. These numbers
come from the code, not an estimate; regenerate them if weights change.

---

## 5. Cross-module dependencies

```
drone_env.py
  └─ calls is_low_battery()    ←  masking.py
  └─ calls action_mask()       ←  masking.py
  └─ calls build_obs()         ←  observation.py
  └─ calls compute_reward()    ←  reward.py
  └─ calls CommandCenter        ←  command_center.py

observation.py
  └─ calls action_mask()       ←  masking.py
  └─ calls cc.known_any()      ←  command_center.py
  └─ calls cc.last_report_any() ← command_center.py

reward.py
  └─ reads W (defaults) merged with cfg.reward_weights
  └─ reads state.battery_spent (set by drone_env.py), state.victims, drone.pending

Member 4 eval module (future)
  └─ calls cc.summary()        ←  command_center.py
  └─ calls cc.coverage_fraction(), cc.mean_victim_report_delay(), etc.
```

---

## 6. Change protocol

- **Reward weights** (`W` in `reward.py`, or `reward_weights` in the config): change freely, no spec PR needed. Run `python -m pytest tests/test_part2.py::TestReward tests/test_member2_fixes.py` after any weight change. The hazards-versus-victims balance test fails if hazard rewards grow large enough to be farmed.
- **Observation channels** (count or order): requires a spec PR that bumps `N_CHANNELS` and updates §8.1 of `env_spec.md`. Member 3 must be notified as this changes the actor input shape.
- **Vec features** (count): same — requires spec PR, `N_VEC` bump, Member 3 notification.
- **Low-battery threshold**: `low_battery_frac` in `EnvConfig`; `is_low_battery()` reads it, so `drone_env.py` and tests follow automatically.
- **`refresh_age`**: this is a config key in `EnvConfig` (Member 1), not hardcoded here. Changing it in a YAML or config call affects staleness behaviour with no code change.
- **Adding a new event type**: add a handler branch in `compute_reward()` and a corresponding test case. If the event carries new fields, update §9 of `env_spec.md`.