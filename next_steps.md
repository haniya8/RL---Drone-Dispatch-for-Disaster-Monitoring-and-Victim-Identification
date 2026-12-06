# Next steps (handover)

Training is **done**. A full MAPPO run finished and the results are in Google Drive.
The code is complete and all tests pass (`171 passed`). What's left is **running the
trained model through the rest of the evaluation harness** — the training notebook only
produced a metrics table and a return curve, so three evaluation outputs still need to be
generated. Details below.

## What already exists

- **Trained checkpoint + logs** in Drive: `drone_mappo/run1/` (or wherever the run was
  saved) — contains `final.pt`, intermediate `ckpt_*.pt`, and `metrics.csv`.
- **Trained on commit `7d45033`** (origin/main). Check out that commit so the checkpoint
  loads cleanly — the network shape is rebuilt from the env's observation/action shapes,
  so the code must match the weights.
- **Config used:** `configs/train_small.yaml`, with `--total-env-steps 1000000`.
- Before you start: confirm the run reached 1,000,000 steps (look at the last `env_steps`
  value in `metrics.csv`). If it stopped early (Colab timeout), note the real number — the
  run may need to be resumed.

## Setup

```bash
git checkout 7d45033          # match the code to the checkpoint
pip install -r requirements.txt
python -m pytest tests -q     # sanity check: should be 171 passed
```

Download `final.pt` from the Drive folder to somewhere local (the steps below assume it's
in the repo root). This is all CPU work — no GPU / Colab needed.

## What's left to do: run `final.pt` through the eval harness

The eval harness (`drone_rl.eval`) is policy-agnostic — the trained agent plugs in via
`MappoPolicy` and runs through the same tools as the baselines. The training notebook
(`notebooks/colab_train.ipynb`, cell 10) only produced:

- a metrics table (`mappo` vs `heuristic` vs `random`), and
- the `ep_return_mean` training curve.

The following **three** outputs have **not** been generated against the trained model yet.
They're the remaining technical deliverables.

### 1. Comparison figures (including mappo)

`python -m drone_rl.eval --plots out/` makes comparison PNGs, but that CLI only knows the
**baselines** — the trained agent is not in it. So the figures that *include mappo* have to
be made by calling the plot functions directly (see script below).

### 2. Replay GIF of the trained agent

`replay.animate` exists, but the CLI only records the **heuristic** baseline. A GIF of the
*trained* policy acting has not been made — this is the qualitative "what did it learn"
result.

### 3. OOD / robustness evaluation (the big one — not run at all)

`drone_rl.eval.seeds.ood_variants` defines shifted environments (larger grid, more drones,
low battery, high severity) and `run_ood` evaluates a policy across them. The whole point of
the size-independent observation is that the *same* trained actor runs on these without
retraining. **This has never been run against the trained model** and is the most
interesting robustness result.

## Script to generate all three

Save as `evaluate_trained.py` in the repo root and run `python evaluate_trained.py`
(after downloading `final.pt`). Runs on CPU in a couple of minutes.

```python
import os
from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.training import MappoPolicy
from drone_rl.baselines import make_baseline
from drone_rl.eval import compare, format_table, test, run_ood
from drone_rl.eval.seeds import ood_variants
from drone_rl.eval import plots, replay
from drone_rl.eval.runner import run_episode

os.makedirs("out", exist_ok=True)
cfg = EnvConfig()
env = DroneEnv(cfg)
trained = MappoPolicy.from_checkpoint("final.pt", env, device="cpu")
pols = {"mappo": trained,
        "heuristic": make_baseline("heuristic"),
        "random": make_baseline("random")}

# (1) comparison FIGURES including mappo
res = compare(cfg, pols, seeds=test(30), collect_step_log=True)
agg = {n: res[n]["aggregate"] for n in res}
print(format_table(agg))
plots.plot_metric_bars(
    agg,
    keys=["victim_report_rate", "coverage_fraction", "mean_victim_delay",
          "duplicate_ratio", "return", "collision"],
    save_path="out/mappo_comparison.png")
step_logs = {n: [ep["step_log"] for ep in res[n]["episodes"]] for n in res}
plots.plot_time_series(step_logs, "coverage_fraction",
                       save_path="out/coverage_over_time.png")

# (2) replay GIF of the TRAINED agent
renv = DroneEnv(cfg.replace(record=True))
run_episode(renv, trained, seed=test(1)[0])
replay.animate(renv.trajectory, replay.statics_from_env(renv),
               save_path="out/mappo_run.gif")

# (3) OOD robustness table — the unrun result
print(format_table(run_ood(ood_variants(cfg, n_seeds=30), trained)))
```

## How to read the results

The key question the project is answering: **did the trained agent beat the hand-coded
baselines?** In the comparison table, mappo should show higher `victim_report_rate` and
`coverage_fraction`, lower `mean_victim_delay`, vs the `heuristic`.

- If **yes** → that's the headline result.
- If **no** (mappo ≤ heuristic) → still a valid finding (needs more steps? reward shaping?
  the heuristic is just strong?). Worth discussing either way.

For the OOD table, the interesting bit is how much performance drops on the shifted
variants vs `in_dist` — that's the generalization story.

## Where things live (quick map)

| Path | What |
|---|---|
| `drone_rl/training/train.py` | the MAPPO training loop (what produced the run) |
| `drone_rl/training/policy.py` | `MappoPolicy.from_checkpoint` — loads `final.pt` |
| `drone_rl/eval/runner.py` | `compare`, `evaluate`, `run_ood` |
| `drone_rl/eval/seeds.py` | train/val/test split + `ood_variants` |
| `drone_rl/eval/plots.py` | `plot_metric_bars`, `plot_time_series` |
| `drone_rl/eval/replay.py` | `animate` (GIF) |
| `configs/train_small.yaml` | the training config used |
| `notebooks/colab_train.ipynb` | the Colab training notebook |
| `README.md` → Training section | run/evaluate quickstart |
