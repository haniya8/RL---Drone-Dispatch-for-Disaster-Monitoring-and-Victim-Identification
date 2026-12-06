# Cooperative Drone Dispatch for Disaster Monitoring (MARL)

A PettingZoo `ParallelEnv` simulating a team of battery-constrained drones that search a
post-disaster grid, detect victims and hazards (fire, flood, blocked road, rubble) and report
them to a command center. Trained with MAPPO (shared actor, centralized critic).

The source of truth for the design is [env_spec.md](env_spec.md).

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

## Usage

```python
from drone_rl import DroneEnv, EnvConfig

cfg = EnvConfig.from_yaml("configs/small.yaml")
env = DroneEnv(cfg)
obs, info = env.reset(seed=0)          # seeds 0-999 train, 1000-1099 val, 2000-2099 test
obs, rew, term, trunc, info = env.step({a: 4 for a in env.agents})
env.state()                            # fixed-size global vector for the centralized critic
```

Each agent's observation is `{"local": (12,7,7), "vec": (8,), "action_mask": (7,)}`; sample
actions only where `action_mask == 1`.

### Baselines and evaluation (Member 4)

```python
from drone_rl.baselines import make_baseline      # random | greedy | coverage | nearest | heuristic
from drone_rl.eval import compare, aggregate, format_table, val

pols = {n: make_baseline(n) for n in ("random", "heuristic")}
res = compare(cfg, pols, seeds=val(20))           # policy-agnostic runner
print(format_table({n: res[n]["aggregate"] for n in res}))
```

Every policy implements one `act(observations) -> actions` method, so Member 3's
trained agent evaluates through the same harness with no changes. From the shell:

```bash
python -m drone_rl.eval --split test --seeds 30 --plots out/ --replay out/run.gif
```

## Layout

| Path | Owner | Contents |
|---|---|---|
| `drone_rl/env/` | Member 1 | environment, config, map generator, state |
| `drone_rl/obs_reward/` | Member 2 | command center, observation builder, masking, reward |
| `drone_rl/hazards/` | Member 4 | fire/flood dynamics, sensing model |
| `drone_rl/training/` | Member 3 | MAPPO, configs, logging (to be added) |
| `drone_rl/baselines/` | Member 4 | random / coverage / nearest / heuristic baselines (+ greedy) |
| `drone_rl/eval/` | Member 4 | metrics, runner, seeds/OOD, plots, replay |
| `configs/` | shared | small / medium / large presets |
| `tests/` | shared | API, determinism, invariants |

The hazard dynamics (wind- and terrain-driven fire with burnout, slope-driven flood with recession) and the visual/thermal sensing model live in `drone_rl/hazards/`. The observation, masking, reward and command-center modules are Member 2's. Owners may replace them as long as the function signatures in
`env_spec.md` section 13 are kept.

## Workflow

Work on a branch and open a pull request. Member 1 reviews and merges. Nothing merges unless
`python -m pytest tests -q` passes. Changes to observation shapes, actions or events must
also update `env_spec.md`.
