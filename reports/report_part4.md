# Part 4 Design Report — Member 4 (baselines + evaluation)

**Files:** `drone_rl/baselines/{base,policies}.py`, `drone_rl/eval/{seeds,metrics,runner,plots,replay,__main__}.py`
**Spec reference:** `env_spec.md` §9 (events), §12 (seed split), §13 (layout)
**Depends on:** Member 1 (env API, recording) and Member 2 (command-center helpers) — **not** on Member 3.
**Status:** baselines + evaluation stack complete. Tests: `tests/test_part4.py` and `tests/test_member4_fixes.py` (run `python -m pytest tests -q`). Revised after review; see section 9.

This covers the Member 4 work that is independent of the training code. Hazard
dynamics (`hazards/dynamics.py`) and the sensing model (`hazards/sensing.py`)
ship working defaults already; their open design decisions (`env_spec.md` §14,
items 6–7) are tracked separately and are the remaining Member 4 items.

---

## 1. The policy seam (`baselines/base.py`)

Every policy — baseline or learned — implements one method:

```python
class Policy:
    def reset(self, seed=None) -> None: ...
    def act(self, observations: dict[str, obs]) -> dict[str, int]: ...
```

Dict-in / dict-out mirrors the PettingZoo parallel API. **This is the single
integration point with Member 3:** the trained MAPPO actor becomes a `Policy`
and the entire evaluation stack runs on it unchanged. All baselines act from the
observation dict only (no privileged state), so the comparison against a learned
actor is fair. `base.py` also provides reusable obs decoders: channel/vec index
constants, `masked_random`, `move_toward`, `stalest_neighbor_move`,
`strongest_victim_move`.

## 2. Baselines (`baselines/policies.py`)

The proposal's four baselines are `random`, `coverage`, `nearest` and `heuristic`. `greedy` is an extra.

| Name | Proposal baseline | Behaviour |
|---|---|---|
| `random` | Random patrol | Uniform over valid (masked) actions. The performance floor. |
| `coverage` | Fixed coverage paths | Boustrophedon ("lawnmower") sweep. Drone `i` of `n` owns the row band `[i*H/n, (i+1)*H/n)`, sweeps it east/west in lanes one sensing-width apart, and reverses at the band ends. Battery rule and reporting interrupt the sweep. |
| `nearest` | Nearest-unexplored-area dispatch | Heads for the nearest never-visited cell in its 7x7 window; with the window fully explored it keeps a persistent heading and turns when blocked. Drones do not coordinate. |
| `heuristic` | Battery-aware rule-based | Battery rule, then REPORT, then chase victims, SCAN when surroundings are unknown, else steer to the nearest stalest cell. |
| `greedy` | (extra) | REPORT when able; else chase the strongest visible victim; else explore; recharge only when stranded-low. |

**Battery rule (`BatteryManager`).** `coverage`, `nearest` and `heuristic` share one rule: a drone heads home when its battery cannot cover the trip to the nearest station plus a margin of 4 units, then recharges to 90% before leaving again. This takes priority over reporting. The task constants it needs (grid size, battery capacity, move cost) reach a policy through `Policy.configure(cfg)`, which the runner calls before each episode. No map contents are exposed.

All five are registered in `BASELINES`; `make_baseline(name, **kw)` instantiates one.

## 3. Metrics (`eval/metrics.py`)

Computed from the **event stream** (`env_spec.md` section 9), the command-center helpers, and the finished episode's state. `episode_metrics(env, event_log, steps, ep_return)` returns a flat dict. The proposal's list (section 7) maps as follows:

| Proposal metric | Key | Notes |
|---|---|---|
| Victims identified | `victims_detected` | Unique victims. `victim_detected` counts detection *events*, so a victim seen by two drones counts twice. |
| Victims reported | `victims_reported`, `victim_report_rate` | |
| Time to first victim report | `time_to_first_victim_report` | Censored at `max_steps` if no victim was reported, so it can be averaged. |
| Area covered | `coverage_fraction` | Fraction of grid cells any drone has sensed. `reported_fraction` is the separate command-center figure: cells with a report on them. |
| Hazard-reporting delay | `mean_hazard_report_delay` | Mean detect-to-report delay over first reports of hazard cells; NaN if none. |
| Duplicate coverage rate | `duplicate_ratio` | Duplicate cells over all covered cells. |
| Battery usage | `battery_used` | Total units spent, including battery later recharged. |
| Drones that run out of battery | `drones_depleted` | |
| Cumulative team reward | `return` | |

Also reported: victim report delay (`mean_victim_delay`), false positives, collisions, stale dynamic cells, invalid actions. `aggregate(episodes)` gives nan-aware mean/std/n; `format_table` renders a comparison table.

## 4. Runner (`eval/runner.py`)

Policy-agnostic and free of any training import:
- `run_episode(env, policy, seed, collect_step_log=False)` — one episode (calls `policy.configure(env.cfg)` and keeps the events from `env.reset`, so the first sensing footprint is counted); optional per-step coverage/report time series; honours `cfg.record` for replay frames.
- `evaluate(cfg, policy, seeds)` — per-episode metrics over a seed list.
- `compare(cfg, policies, seeds)` — several policies on the same seeds.
- `run_ood(variants, policy)` — across the OOD suites.

## 5. Seeds & OOD (`eval/seeds.py`)

Fixed split from `env_spec.md` §12: `val` = 1000–1099, `test` = 2000–2099.
`ood_variants(cfg)` builds the generalization suites (larger grid, more drones,
tighter battery, higher severity). A test asserts the actor observation shape is
identical across all of them — the size-independence guarantee.

## 6. Plots & replay (`eval/plots.py`, `eval/replay.py`)

matplotlib is imported lazily, so the rest of `drone_rl.eval` imports without it.
`plots` covers policy/episode results only (grouped metric bars, coverage-over-
time with shorter episodes carried forward at their final value, OOD bars); **training-curve plots that read Member 3's logs are
deliberately excluded** as out-of-scope-until-M3. `replay` renders recorded
trajectories (terrain, stations, fire, flood, reported vs. unreported victims,
drones) to a PNG frame or an animated GIF.

## 7. CLI

```bash
python -m drone_rl.eval --split test --seeds 30 --plots out/ --replay out/run.gif
```

## 8. Integrating the trained agent (for Member 3)

Wrap the actor to implement `act(observations) -> {agent: int}`, sampling only
where `action_mask == 1`, then:

```python
from drone_rl.eval import compare
res = compare(cfg, {"mappo": trained, "heuristic": make_baseline("heuristic")},
              seeds=test())
```

No change to metrics, runner, plots, or replay is required.

---

## 9. Review fixes and current results

A review of the first version found defects that made the baselines weaker than they should be, which would have made a trained policy look better than it is. Each fix has a regression test in `tests/test_member4_fixes.py`.

| Problem found | Fix |
|---|---|
| `coverage`: drones that start on the same station had the same heading and moved in lockstep (about 72 collisions per episode) | One row band per drone, sweeping lanes one sensing-width apart |
| `heuristic`: returned at a fixed 20% battery whatever the distance, and lost 2.4 of 3 drones | Distance-aware return with a margin and recharge to 90% (`BatteryManager`) |
| Exploration tie-break always chose the first cell in scan order, so drones drifted north | Nearest of the stalest cells, ties broken at random |
| No "nearest-unexplored" baseline (the proposal names four) | Added `nearest` |
| `coverage_fraction` measured cells with a report on them, not area covered (0.21 shown against about 42% actually sensed) | Now the fraction of cells sensed; the old figure is `reported_fraction` |
| Missing proposal metrics: time to first report, hazard-reporting delay, battery use; "victims identified" double-counted | Added `time_to_first_victim_report`, `mean_hazard_report_delay`, `battery_used`, unique `victims_detected` |
| `env.reset` discarded the first sensing events, so tallies missed the first footprint | `reset` now returns them in `infos[agent]["events"]` and the runner counts them |
| Coverage-over-time plot cut every curve to its shortest episode | Shorter episodes are carried forward at their final value |
| While heading home, a drone alternated REPORT and a move, so it moved at half speed and ran out of battery | Battery rule takes priority over reporting |

**Results after the fixes** (default small preset: 16x16, 3 drones, 8 victims, 200 steps; 20 validation seeds, mean over episodes; single run, not tuned):

| Metric | random | greedy | coverage | nearest | heuristic |
|---|---|---|---|---|---|
| victim_report_rate | 0.36 | 0.77 | 0.95 | 0.94 | 0.92 |
| coverage_fraction | 0.42 | 0.85 | 0.96 | 0.98 | 0.97 |
| mean_victim_delay | 4.07 | 0.63 | 2.12 | 2.41 | 1.85 |
| time_to_first_victim_report | 7.5 | 5.3 | 5.1 | 5.3 | 5.8 |
| duplicate_ratio | 0.78 | 0.29 | 0.75 | 0.82 | 0.87 |
| battery_used | 129 | 121 | 449 | 448 | 461 |
| collision | 1.3 | 1.8 | 23.3 | 48.4 | 38.1 |
| drones_depleted (of 3) | 3.0 | 3.0 | 0.0 | 0.0 | 0.0 |
| return | -5.6 | 111 | 149 | 62 | 75 |

**What these results mean for the project.** The rule-based baselines now report 92 to 95% of victims and cover 96 to 98% of the small map without losing a drone. A learned policy therefore has little room to beat them on that preset, so the comparison should include the medium and large presets and the out-of-distribution suites (for example the 32x32 grid with a 3-drone team and unchanged battery, where `coverage` falls to 25% area and `nearest` to 37%). The baselines also collide often because uncoordinated drones share stations, which a cooperative policy could improve on.
