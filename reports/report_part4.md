# Part 4 Design Report — Member 4 (baselines + evaluation)

**Files:** `drone_rl/baselines/{base,policies}.py`, `drone_rl/eval/{seeds,metrics,runner,plots,replay,__main__}.py`
**Spec reference:** `env_spec.md` §9 (events), §12 (seed split), §13 (layout)
**Depends on:** Member 1 (env API, recording) and Member 2 (command-center helpers) — **not** on Member 3.
**Status:** baselines + evaluation stack complete; 16 tests in `tests/test_part4.py` pass (106 total).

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

| Name | Behaviour |
|---|---|
| `random` | Uniform over valid (masked) actions. The performance floor. |
| `greedy` | REPORT when able; else move onto the strongest visible victim (SCAN on it); else explore; recharge only when stranded-low. |
| `coverage` | Boustrophedon ("lawnmower") sweep using normalized position in `vec`; report/recharge interrupts. |
| `heuristic` | Battery-aware search: recharge when critical → REPORT → chase victims → SCAN when surroundings unknown → steer to the stalest cell. Strongest baseline. |

All four are registered in `BASELINES`; `make_baseline(name, **kw)` instantiates
one.

## 3. Metrics (`eval/metrics.py`)

Pure functions of the **event stream** (`env_spec.md` §9) plus Member 2's
command-center helpers (`report_part2.md` §1.4) — nothing is re-derived from raw
state. `episode_metrics(env, event_log, steps, ep_return)` returns a flat dict:
victim report rate and mean delay, coverage fraction, duplicate ratio, hazard
reports, false positives, stale dynamic cells, collisions, depletions, invalid
actions, and episode return. `aggregate(episodes)` gives nan-aware mean/std/n;
`format_table` renders a comparison table.

## 4. Runner (`eval/runner.py`)

Policy-agnostic and free of any training import:
- `run_episode(env, policy, seed, collect_step_log=False)` — one episode; optional per-step coverage/report time series; honours `cfg.record` for replay frames.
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
time, OOD bars); **training-curve plots that read Member 3's logs are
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
