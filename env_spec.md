# Environment Specification: Cooperative Drone Monitoring (v0.1 DRAFT)

Owner: Member 1. Consumers: Members 2, 3, 4.
Status: **DRAFT for team sign-off.** Once all members approve, this is frozen. Changes after that go through a PR that edits this file and bumps the version.

Items marked **[DECISION]** are proposed defaults that the team should confirm or change before freeze (see section 14).

---

## 1. Purpose and scope

A 2D grid-world simulator in which a team of battery-constrained drones searches a post-disaster area. The drones detect victims and hazards (fire, flood, blocked road, rubble zone) and report them, with timestamps, to a command center. API: **PettingZoo `ParallelEnv`** (Gym-compatible wrappers can sit on top). Training algorithm: MAPPO with a shared actor and a centralized critic.

Design rules that follow from the proposal:
- All agents are homogeneous, so the policy is shared.
- **The observation shape must not depend on grid size or number of drones.** This lets one policy be trained on small maps and tested on larger maps and different team sizes (generalization).
- Everything that varies across experiments is a config key (section 11).

---

## 2. World model

Grid of `H x W` cells, with coordinates `(row, col)`, `(0,0)` at top-left. One cell is one unit of space. One step is one unit of time.

### 2.1 Static layers (set by the map generator, Member 1)

| Layer | Values | Meaning |
|---|---|---|
| `terrain` | `0=OPEN`, `1=BLOCKED_ROAD`, `2=RUBBLE` (damaged building or rubble zone, one hazard type as in the proposal) | Drones fly, so they can move over every cell type. `BLOCKED_ROAD` and `RUBBLE` are **features to detect and report**, not movement obstacles. **[DECISION: drones fly everywhere]** |
| `stations` | boolean mask | Charging station cells |

Notes:
- Drones fly, so terrain never blocks movement. Terrain affects what must be *found and reported*, and it can hide victims (rubble raises victim occlusion in the sensor model, Member 4).
- The grid boundary is a wall. A move off the grid is a no-op (the drone stays put) and still costs battery.

### 2.2 Dynamic hazard layers (Member 4 owns the dynamics)

| Layer | Type | Meaning |
|---|---|---|
| `fire` | bool `HxW` | Burning cells. Spreads to 4-neighbours at `fire_spread_rate * severity` per burning neighbour, scaled by fuel (rubble x`fire_rubble_boost`, blocked road x`fire_road_damping`) and wind (`1 + wind_strength * cos(angle to wind)`). A cell burns out after about `fire_burn_time` steps and joins `burned`; burned cells never reignite. |
| `flood` | bool `HxW` | Flooded cells. Spreads at `flood_spread_rate * severity`, scaled by `1 + flood_slope_gain * (src_elev - dst_elev)` (water runs downhill). Recedes with probability `flood_recede_rate * elevation` per step. |
| `burned` | bool `HxW` | Cells that have burned out. Internal to the dynamics; not observed. |
| `elevation` | float `HxW` in [0,1] | Smooth height field from the map generator (separate RNG stream `[seed, 2]`, so existing maps are unchanged); initial flood basins are low. `wind` is a unit vector drawn from the same stream. Neither is observed. |

**Mutual exclusion [DECISION]:** a cell can never be both on fire and flooded. Flood wins: fire cannot spread into a flooded cell, and when flood spreads into a burning cell the fire is extinguished. The generator never places both in one cell, and Member 4's `hazards.step` enforces the rule every step. Hazards also never spread into charging-station cells, so stations stay safe. Fire or flood can still overlap with terrain, for example a flooded `BLOCKED_ROAD` or a burning `RUBBLE` cell. Victims can sit in any of these cells.

`BLOCKED_ROAD` and `RUBBLE` are static for v0.1 and may become dynamic later. They are reported once. Fire and flood change over time, so they need **re-observation** (the `info_age` mechanic, section 7).

### 2.3 Victims

- A victim is `(row, col, id)`. There are `n_victims` per episode, placed by the generator with a bias toward `RUBBLE` cells (`victim_rubble_bias`).
- Victims are static. They have a `detected_step` (or `None`) and a `reported_step` (or `None`).
- A victim is **identified** when a drone detects it. It counts as **reported** only when a REPORT action delivers it to the command center.

### 2.4 Drones

Per-drone state:

| Field | Meaning |
|---|---|
| `pos` | `(row, col)` |
| `battery` | float, `0..battery_capacity` |
| `status` | `ACTIVE`, `DEPLETED` (terminal, unavailable for the rest of the episode) |
| `pending` | list of detections made but not yet reported, each `(kind, cell, detect_step, confidence)` |

All drones start on a charging station (cycled if drones > stations) at full battery. Several drones may occupy the same cell, but this triggers a `COLLISION` event (penalized by Member 2).

---

## 3. Action space

`Discrete(7)` per drone:

| ID | Name | Effect | Battery cost (default) |
|---|---|---|---|
| 0 | `NORTH` | row - 1 | `move_cost = 1.0` |
| 1 | `SOUTH` | row + 1 | `move_cost` |
| 2 | `EAST` | col + 1 | `move_cost` |
| 3 | `WEST` | col - 1 | `move_cost` |
| 4 | `SCAN` | Hover and run an active, high-quality sensor sweep | `scan_cost = 1.2` |
| 5 | `REPORT` | Send **all** `pending` detections to the command center | `report_cost = 0.5` |
| 6 | `RECHARGE` | Gain `recharge_rate` battery. Only valid on a station cell | 0 |

**[DECISION]** REPORT has no range limit. It sends everything pending at once, and each item's delay is `step - detect_step`. This keeps the action space small. The cost to the drone is the lost step and the battery. A more complex alternative would be a limited radio range, which we are not doing for v0.1.

### 3.1 Action masking (Member 2 implements; the env only calls the hook)

Invalid actions are masked. The mask is a `bool[7]` returned in the observation.
- `REPORT` is valid only if `len(pending) > 0`.
- `RECHARGE` is valid only if the drone is on a station and `battery < battery_capacity`.
- `SCAN` is valid only if `battery >= scan_cost`.
- Move actions are valid only if `battery >= move_cost`. (Moves off the grid are *not* masked in v0.1. They are a wasteful no-op the agent learns to avoid.)
- A `DEPLETED` drone ignores whatever action it picks. Its mask is `[False]*6 + [True]` (only index 6 is left set), so the mask is never all-False, which would break masked sampling. The env treats the action as a no-op.

If an invalid action is submitted anyway (for example by a baseline), the env treats it as an idle no-op that costs `idle_cost` and emits an `INVALID_ACTION` event. If no action is valid, index 6 is set in the mask as an idle fallback, so the mask is never all-False. The mask is a bool `[7]` in the code, and the observation carries it as `int8` 0/1 because gymnasium's `MultiBinary` space requires that.

---

## 4. Battery model

- Start at `battery_capacity` (default 40).
- Costs are applied per action as in section 3. Hover/idle with no valid action costs `idle_cost = 0.2`.
- `RECHARGE` on a station adds `recharge_rate` (default 8) per step, clipped at capacity. It is one action per step, with no teleport-to-full.
- If `battery <= 0` and the drone is **not on a station**, it becomes `DEPLETED` permanently. This is the "unavailable" state in the proposal.
- If `battery <= 0` **on a station**, the drone stays `ACTIVE` and can only RECHARGE (everything else is masked).

---

## 5. Sensing and detection (Member 4 implements; the env calls it)

Simulated visual/thermal detection returning candidates **with confidence**.

Interface:

```python
def detect(state, agent_id, scanning: bool) -> list[Detection]
# Detection = (kind, cell, confidence)
# kind in {"victim", "fire", "flood", "blocked_road", "rubble"}
```

Proposed behaviour (Member 4 owns the exact model):
- **Passive sensing** every step with radius `sense_radius_passive = 1` and lower confidence.
- **SCAN** uses radius `sense_radius_scan = 2` with higher confidence.
- The probability of detecting a victim falls with distance and with occlusion (`RUBBLE` cells reduce it). A false-positive rate `false_positive_rate` produces occasional spurious victim candidates.

Default model (`drone_rl/hazards/sensing.py`): two independent sensors, visual and thermal. A target is detected with `q * dist_factor * (1 - (1-pv)(1-pt))`, where `q` is `detect_prob_scan` or `detect_prob_passive`. Visual favours fire, flood and terrain; thermal favours people and fire. Rubble over a victim hides it from the camera and blunts thermal contrast (scaled by `rubble_occlusion`); smoke from fire within 2 cells degrades the camera on non-fire targets and within 1 cell the thermal contrast of victims. Confidence rises with detection probability. False positives are more frequent near fire. Locations carry no noise. Known limitation: the command center never learns that a hazard has ended (burnout, flood recession), so its map of a dynamic hazard can show cells that are no longer hazardous.
- Confidence is a float in `[0,1]`.

The env then does:
1. New detections not already known (by this drone) are appended to `pending`.
2. A detection of an already-reported static item adds nothing, unless it is fire or flood and the stored info is stale (section 7).

---

## 6. Command center and reporting (Member 2 implements)

State kept by the command center:
- `known[kind]`: HxW float map, 0 if unknown, else the **confidence** of the latest report.
- `last_report_step`: HxW int map of when each cell's info was last reported (`-1` = never).
- Per-victim `detected_step` and `reported_step`, giving the **report delay** = `reported_step - detected_step`.

When a drone takes REPORT, the env passes its `pending` list to `command_center.receive(reports, step)`. The command center updates its maps and emits events (section 9). The drone's `pending` is then cleared.

---

## 7. Information age

For dynamic hazards (fire, flood), the command center's knowledge goes stale. Define `info_age[r,c] = step - last_report_step[r,c]` for cells that have a known hazard. Reward terms can penalize high age or reward refreshing it (Member 2). The local observation includes a normalized age channel (section 8).

---

## 8. Observation space

`reset()` and `step()` return, **per agent**, a dict:

```python
obs[agent] = {
    "local":       float32[C, K, K],   # egocentric window, K = 2*obs_radius + 1
    "vec":         float32[V],
    "action_mask": bool[7],
}
```

Default `obs_radius = 3`, so `K = 7`. Cells outside the grid are zero-padded, and a `valid` channel marks them.

### 8.1 `local` channels (C = 12 proposed)

| Idx | Channel | Source | Note |
|---|---|---|---|
| 0 | `valid` | env | 1 if the cell is inside the grid |
| 1 | `terrain_open` | env | one-hot terrain, **only for cells the command center knows or this drone has sensed**; otherwise 0 |
| 2 | `terrain_blocked` | env | as above |
| 3 | `terrain_rubble` | env | as above |
| 4 | `station` | env | stations are known in advance (see 8.3) |
| 5 | `fire_seen` | M2 builds | visible now (inside current sensing footprint) |
| 6 | `flood_seen` | M2 builds | visible now |
| 7 | `victim_seen` | M2 builds | detection confidence for visible candidates |
| 8 | `other_drones` | env | count of other drones in the cell |
| 9 | `reported_any` | M2 builds | command center knows something here (hazard or victim) |
| 10 | `info_age` | M2 builds | normalized staleness of the reported info (`min(age / age_norm, 1)`) |
| 11 | `visit_age` | M2 builds | steps since **any** drone covered this cell, normalized. This is the coverage and duplicate-coverage signal |

The channel count `C` and the order are part of the contract. If Member 2 needs another channel, it is added at the end and `C` is bumped through a spec PR.

### 8.2 `vec` (V = 8 proposed)

| Idx | Feature |
|---|---|
| 0, 1 | own position, normalized `row/H, col/W` |
| 2 | battery fraction |
| 3 | time-remaining fraction |
| 4, 5 | unit direction (drow, dcol) to the **nearest station** |
| 6 | normalized distance to the nearest station (`dist / (H+W)`) |
| 7 | `len(pending)` clipped and normalized (`min(n,5)/5`) |

### 8.3 Information assumptions **[DECISION]**
- Station locations are known to every drone (they are listed in `vec` and the `station` channel).
- Terrain (blocked, rubble) is **unknown until sensed or reported**. Exploration is the point of the task.
- Drones share information **only through the command center**, via the `reported_any`/`info_age` channels. There is no free peer-to-peer sharing, so coordination has to emerge through reporting and through `other_drones`.

### 8.4 Why this is size-independent
Everything above is a fixed-size egocentric crop plus scalars, so the same actor network works on any grid size and any number of drones. This satisfies the unseen-maps and team-size generalization goal.

### 8.5 Global state for the centralized critic

`env.state() -> float32[...]` returns the critic input. **[DECISION]** For v0.1 this is a concatenation of:
- all drones' `vec` features (padded to `max_drones`, with a presence flag),
- downsampled global maps (`known` coverage, true fire, true flood, victim reported/unreported) pooled to a fixed `state_grid x state_grid` (default 16x16).

The critic may use ground truth (centralized training), but the actor never does. Member 3 owns the critic architecture. Member 1 guarantees `state()` has a fixed shape per config.

---

## 9. Events (the contract between env, reward and metrics)

Each `step()` produces an `events` list, which is also placed in `info`. Rewards (Member 2) and metrics (Member 4) are both **functions of events**, so nobody has to re-derive them from raw state.

| Event | Fields | Emitted when |
|---|---|---|
| `NEW_AREA_COVERED` | agent, n_cells | Cells newly scanned or sensed for the first time |
| `DUPLICATE_COVERAGE` | agent, n_cells | Cells covered within `dup_window` steps by another drone, or by this drone more than one step ago. Overlap with the drone's own previous-step footprint is not counted, so normal flight is not penalized |
| `VICTIM_DETECTED` | agent, victim_id, confidence, is_false_positive | Detection added to `pending` |
| `VICTIM_REPORTED` | agent, victim_id, delay | REPORT delivers a true victim |
| `FALSE_VICTIM_REPORTED` | agent | REPORT delivers a false positive |
| `HAZARD_DETECTED` | agent, kind, cell | New hazard detection added to `pending` |
| `HAZARD_REPORTED` | agent, kind, cell, delay, is_update | REPORT delivers a hazard. `is_update` means it refreshes a stale fire or flood cell |
| `COLLISION` | cell, agents | Two or more drones in the same cell after movement |
| `LOW_BATTERY_RETURN` | agent | Reserved for reward shaping (the drone is on a station and below `low_battery_frac`) |
| `RECHARGED` | agent, amount | RECHARGE executed |
| `DEPLETED` | agent | Drone ran out of battery away from a station |
| `INVALID_ACTION` | agent, action | An invalid action was submitted |
| `EPISODE_END` | reason | Termination |

---

## 10. Step order (per `env.step(actions)`)

1. Validate actions. Replace invalid ones with a no-op and emit `INVALID_ACTION`. Depleted drones are no-ops.
2. Apply movement, then SCAN/REPORT/RECHARGE for all drones, and apply battery costs.
3. Mark drones `DEPLETED` if applicable.
4. Run sensing: `detect()` for each active drone. Append detections to `pending`. Emit coverage and detection events.
5. Process REPORT actions through the command center. Emit report events.
6. Detect collisions.
7. Advance hazard dynamics: `hazards.step(state)` (Member 4).
8. Compute rewards from events: `compute_reward(state, events) -> dict[agent, float]` (Member 2).
9. Increment `t`. Check termination.
10. Build observations and masks (Member 2's builder) and return.

Sensing happens before hazards advance, so a drone sees the world as it was when it acted.

---

## 11. Config keys

All in a YAML file, loaded into a dataclass `EnvConfig`. **Defaults for the baseline "small" setup:**

| Key | Default | Note |
|---|---|---|
| `grid_h`, `grid_w` | 16, 16 | Curriculum: 16 -> 24 -> 32 |
| `n_drones` | 3 | Curriculum: 3 -> 5 -> 8 |
| `n_stations` | 2 | |
| `n_victims` | 8 | |
| `max_steps` | 200 | Mission time limit |
| `battery_capacity` | 40 | |
| `move_cost`, `scan_cost`, `report_cost`, `idle_cost` | 1.0, 1.2, 0.5, 0.2 | |
| `recharge_rate` | 8.0 | |
| `obs_radius` | 3 | |
| `sense_radius_passive`, `sense_radius_scan` | 1, 2 | |
| `false_positive_rate` | 0.02 | |
| `hazard_mode` | `both` | `both`, `fire` or `flood`: which dynamic hazards the generator creates. With `fire` or `flood`, the other hazard never appears in the episode |
| `reward_weights` | `{}` | Overrides entries of the default table `W` in `obs_reward/reward.py`, for reward ablations. Unknown keys raise an error |
| `low_battery_frac` | 0.25 | At or below this battery fraction a drone is low; recharging then emits `LOW_BATTERY_RETURN` |
| `incident_density` | 0.08 | Fraction of cells that are initial hazards |
| `fire_spread_rate`, `flood_spread_rate` | 0.05, 0.03 | Per-step per-neighbor probability, scaled by `severity` |
| `wind_strength`, `fire_burn_time` | 0.5, 40 | Downwind bias; mean steps a cell burns |
| `fire_rubble_boost`, `fire_road_damping` | 1.5, 0.4 | Fuel multipliers by terrain |
| `flood_slope_gain`, `flood_recede_rate` | 6.0, 0.04 | Downhill bias; recession scaled by elevation |
| `severity` | 1.0 | Scalar multiplier on density and spread rates (for the "moderate change in severity" tests) |
| `victim_rubble_bias` | 0.6 | |
| `dup_window` | 10 | |
| `state_grid` | 16 | Critic downsample size |
| `seed` | 0 | |
| `record` | false | Log full trajectories for the replay animation |

Presets live in `configs/` (`small.yaml`, `medium.yaml`, `large.yaml`, `eval_*.yaml`).

---

## 12. Map generator and train/test split (Member 1)

`generate_map(cfg, seed) -> MapSpec` is fully determined by `(cfg, seed)`.

- **Layout families** (for variety): `grid_city` (regular blocks and roads), `organic` (random blobs), `dense_rubble`, `riverside` (a flood-prone strip). The family is chosen from the seed.
- **Guarantees:** stations are placed on open cells, and stations are spread apart. Every victim is within reach of a station given `battery_capacity` (the task must be solvable).
- **Seed split (fixed, never changes):**
  - **train:** seeds `0 .. 999`
  - **val:** seeds `1000 .. 1099` (hyperparameter selection)
  - **test:** seeds `2000 .. 2099` (reported results, used only for final evaluation)
  - **OOD test:** the test seeds run at larger grids, other team sizes, other battery capacities and higher `severity`.
- The env takes `reset(seed=...)`. Training samples seeds from the train range. Evaluation uses explicit seed lists.

---

## 13. Code layout and module interfaces

```
drone_rl/
  env/
    drone_env.py        # ParallelEnv: reset/step/state, step order (M1)
    state.py            # State dataclass (M1)
    map_gen.py          # generate_map (M1)
    config.py           # EnvConfig (M1)
  hazards/
    dynamics.py         # step(state) -> None   fire/flood spread (M4)
    sensing.py          # detect(state, agent, scanning) (M4)
  obs_reward/
    command_center.py   # receive(), known maps, delay tracking (M2)
    observation.py      # build_obs(state, agent) -> dict (M2)
    masking.py          # action_mask(state, agent) -> bool[7] (M2)
    reward.py           # compute_reward(state, events) -> dict (M2)
  training/             # MAPPO, configs, logging, checkpoints (M3)
  baselines/            # 4 baselines (M4)
  eval/                 # metrics, plots, replay (M4)
  configs/
  tests/
  env_spec.md
```

**Stub rule:** until a member delivers their module, `drone_env.py` imports a stub from the same path with the same signature (no-op hazards, a reward that returns 0, a trivial mask). This lets everyone run the env from day one, and replacing a stub never requires changing `drone_env.py`.

### Required public API (M1 guarantees)
- `env = DroneEnv(cfg)`
- `obs, infos = env.reset(seed=int)`
- `obs, rewards, terminations, truncations, infos = env.step(actions)` where each is a dict keyed by agent name (`drone_0`, ...)
- `env.state()` for the critic
- `env.agents`, `env.possible_agents`, `observation_space(agent)`, `action_space(agent)`
- `infos[agent]["events"]` holds that step's events. `reset()` also returns `infos[agent]["events"]`, holding the events from the initial sensing footprint, so event tallies are complete. A `DEPLETED` drone stays in the agent list (a masked no-op) until the episode ends, so the batch dimension stays constant.
- Termination: `max_steps` reached (**truncation**) or all drones `DEPLETED` (**termination**). **[DECISION]** There is also an optional flag `end_when_all_reported` (default false).

### Tests M1 will ship
- `pettingzoo.test.parallel_api_test`
- Random-action rollouts for 100 seeds with no crashes
- An invariant check that `fire & flood` is empty after every step
- Same seed gives identical rollouts (determinism)
- Observation and state shapes are constant across `grid_*` and `n_drones` configs

---

## 14. Open decisions for the team

1. **Drones fly everywhere** (terrain does not block movement): ok? (Section 2.1)
2. **REPORT is range-free and sends all pending items at once.** (Section 3)
3. **Information model:** stations known, terrain unknown until sensed, sharing only through the command center. (Section 8.3)
4. **Local window 7x7, 12 channels, 8 scalars.** Does Member 2 want any channel added or removed before freeze? (Section 8)
5. **Critic state:** pooled 16x16 global maps plus per-drone vectors. Is this enough for Member 3? (Section 8.5)
6. **Default battery numbers and episode length** (40 / 200). Member 4 should sanity-check against baseline behavior.
7. **Spread-rate semantics** (per-step per-neighbor probability) and the sensor model details: Member 4 to finalize.
8. **Seed split** (train 0-999, val 1000-1099, test 2000-2099): ok to lock?
9. **Event list** (section 9): does Member 2 need extra events for reward terms, and Member 4 for metrics?

## 15. Change process

- This file is the source of truth. Code follows the spec.
- Spec changes go through a PR that also bumps the version at the top. Member 1 reviews and merges.
- After freeze, shape-changing edits (channels, actions, events) are announced to all members.
