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

### Training (Member 3, MAPPO)

MAPPO with a shared actor and a centralized critic (CTDE). Needs PyTorch
(`pip install torch --index-url https://download.pytorch.org/whl/cpu` for a CPU
build). Device-agnostic — CPU for local smoke tests, GPU on Colab for the long
run.

```bash
python -m drone_rl.training.train --config configs/train_small.yaml
# quick local smoke run:
python -m drone_rl.training.train --total-env-steps 2048 --device cpu --log-dir runs/smoke
```

Metrics stream to `<log_dir>/metrics.csv`; checkpoints to `<log_dir>/*.pt`.
Evaluate a checkpoint through the Member 4 harness (same interface as baselines):

```python
from drone_rl.training import MappoPolicy
from drone_rl.eval import compare
from drone_rl.baselines import make_baseline

env = DroneEnv(cfg)
trained = MappoPolicy.from_checkpoint("runs/mappo_small/final.pt", env)
res = compare(cfg, {"mappo": trained, "heuristic": make_baseline("heuristic")},
              seeds=list(range(2000, 2030)))
```

For the long run on Colab (GPU, checkpoints to Drive) see
[notebooks/colab_train.ipynb](notebooks/colab_train.ipynb).

## Layout

| Path | Owner | Contents |
|---|---|---|
| `drone_rl/env/` | Member 1 | environment, config, map generator, state |
| `drone_rl/obs_reward/` | Member 2 | command center, observation builder, masking, reward |
| `drone_rl/hazards/` | Member 2 | fire/flood dynamics, sensing model |
| `drone_rl/training/` | Member 3 | MAPPO (shared actor, centralized critic), configs, CSV logging, checkpoints |
| `drone_rl/baselines/` | Member 4 | random / greedy / nearest / coverage / heuristic policies |
| `drone_rl/eval/` | Member 4 | metrics, runner, seeds/OOD, plots, replay |
| `configs/` | shared | small / medium / large presets |
| `tests/` | shared | API, determinism, invariants |

The hazard dynamics (wind- and terrain-driven fire with burnout, slope-driven flood with recession) and the visual/thermal sensing model live in `drone_rl/hazards/`. The observation, masking, reward and command-center modules are Member 2's. Owners may replace them as long as the function signatures in
`env_spec.md` section 13 are kept.

## Workflow

Work on a branch and open a pull request. Member 1 reviews and merges. Nothing merges unless
`python -m pytest tests -q` passes. Changes to observation shapes, actions or events must
also update `env_spec.md`.
