# Part 3 Design Report — Member 3 (MAPPO training)

**Files:** `drone_rl/training/{networks,config,mappo,rollout,train,policy}.py`, `configs/train_small.yaml`, `notebooks/colab_train.ipynb`
**Spec reference:** `env_spec.md` §1 (MAPPO), §3.1 (masking), §8.4–8.5 (actor/critic inputs), §12 (seeds)
**Depends on:** Member 1 (env API, `state()`), Member 2 (obs/mask/reward), Member 4 (`drone_rl.eval` for the eval hook).
**Status:** complete; 6 smoke tests in `tests/test_part3.py` pass (120 total). Trained via CPU locally; long runs on Colab GPU.

---

## 1. Algorithm

MAPPO with **centralized training, decentralized execution (CTDE)**:

- **Shared actor** (`networks.Actor`): a small CNN over the `12×7×7` egocentric
  `local` grid concatenated with the `8`-d `vec`, producing logits over the 7
  actions. Invalid actions are masked to `-1e9` before the softmax, so the
  `Categorical` never samples a masked action (env_spec.md §3.1). One network is
  shared by all homogeneous drones, which keeps execution size- and team-size-
  independent (§8.4).
- **Centralized critic** (`networks.Critic`): an MLP over the global
  `env.state()` vector (fixed `2121`-d for the small config). Used only in
  training.

### Cooperative team-reward formulation
Per-agent rewards differ (a reporter earns the victim bonus, collided drones are
penalised), which makes a single value head ill-posed if fit to per-agent
returns. Since the task is cooperative, the critic estimates the **team** return
`V(state)` and advantages use the per-step **team reward** (sum of per-agent
rewards). The shared actor is therefore updated with one well-posed team
advantage. This is a deliberate design choice, noted here for the team.

## 2. Modules

| File | Contents |
|---|---|
| `networks.py` | `Actor` (masked logits), `Critic` (state value); orthogonal init. |
| `config.py` | `TrainConfig` dataclass + YAML loader (hyperparameters). |
| `mappo.py` | `MAPPO`: nets + Adam, `act()` for rollout, PPO `update()` (clip, GAE advantages, value clipping, entropy bonus, grad-norm clip), `save`/`load`. |
| `rollout.py` | `RolloutWorker` (continuous collection with auto-reset on train seeds) and `compute_gae`. |
| `train.py` | Training loop, CSV logging, checkpoints, optional periodic eval, CLI. |
| `policy.py` | `MappoPolicy` — wraps the trained actor as a Member 4 `Policy`. |

## 3. PPO update details

- Advantages: GAE(`γ=0.99, λ=0.95`), normalised per rollout.
- Clipped surrogate objective (`clip_eps=0.2`), clipped value loss, entropy
  bonus (`0.01`), gradient-norm clip (`0.5`), Adam (`lr=3e-4`).
- Minibatching is **step-major**: each sampled step contributes its `n_agents`
  actor samples (shared team advantage broadcast) and one critic sample
  (`state`, team return), so actor and critic stay aligned.

## 4. Integration with Member 4 (the eval seam)

`MappoPolicy` implements the same `act(observations) -> {agent: int}` interface
as the baselines, so **no change to `drone_rl.eval` was required**:

```python
trained = MappoPolicy.from_checkpoint("runs/mappo_small/final.pt", env)
compare(cfg, {"mappo": trained, "heuristic": make_baseline("heuristic")}, seeds=test())
```

Evaluation is greedy (argmax) by default; set `deterministic=False` to sample.
`train.py` can also call a quick greedy eval every `eval_interval` updates and
log `eval_return` / `eval_report_rate` to the CSV.

## 5. Logging and checkpoints

Per-update rows in `<log_dir>/metrics.csv`: `env_steps`, `ep_return_mean`,
`ep_len_mean`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_frac`,
and (when eval runs) `eval_return` / `eval_report_rate`. Checkpoints
(`ckpt_<n>.pt`, `final.pt`) hold actor + critic + optimizer + the train config.
Both are git-ignored.

## 6. Running

```bash
# local smoke test (CPU)
python -m drone_rl.training.train --total-env-steps 2048 --device cpu --log-dir runs/smoke
# full run
python -m drone_rl.training.train --config configs/train_small.yaml
```

Long runs go on Colab (free GPU, leave running); the env step loop is the
CPU-bound bottleneck, so GPU gives a moderate rather than dramatic speed-up. See
`notebooks/colab_train.ipynb` — it clones the repo, installs deps, trains, and
saves checkpoints to Google Drive.

## 7. Smoke-test evidence

An 8-update CPU run (`2048` env steps) showed entropy falling `1.59 → 1.38` with
small, stable KL — the learning signal is present and updates are well-behaved.
Convergence to a competent policy needs the full run (≈1e6 steps).

## 8. Remaining / next

- Full training run on Colab and reporting test-seed + OOD results via Member 4.
- Optional: learning-rate annealing, reward/return normalisation, and a
  recurrent actor if partial observability proves limiting.
