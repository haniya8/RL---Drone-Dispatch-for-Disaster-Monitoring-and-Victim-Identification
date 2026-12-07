## Reproducing the evaluation and experiments

All commands run from the repo root after `pip install -r requirements.txt`.
The trained checkpoint used in the report is `release/final.pt` (copy your `final.pt` there
and commit it; it is small).

| Script | What it produces |
|---|---|
| `python -m experiments.eval_ood --ckpt release/final.pt` | zero-shot OOD shifts + medium/large presets, MAPPO vs baselines, paired bootstrap CIs (`results/ood/`) |
| `python -m experiments.failure_analysis --ckpt release/final.pt` | why episodes end, per-map-family results, worst-seed replay (`results/failure/`) |
| `python -m experiments.train_runs --experiments full --seeds 1 2 --steps 1000000` | extra training seeds (variability across runs) |
| `python -m experiments.train_runs --experiments full no_dup_penalty no_speed_bonus no_hazard_reward no_collision_penalty --seeds 0 1 --steps 300000` | reward-component ablations with a same-budget control |
| `python -m experiments.aggregate --root runs/exp --only 300k` | tables and figures across seeds/experiments |

`bash experiments/run_all.sh` runs everything in order (resumable).
