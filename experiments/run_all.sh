#!/usr/bin/env bash
# Runs every missing experiment in order. Run from the REPO ROOT:  bash experiments/run_all.sh
# Compute estimates use the ~150 env-steps/s your own Part-3 report measured on CPU
# (1M steps ~ 1.9 h per run, 300k ~ 35 min). Steps 3-4 are the expensive ones;
# --jobs N runs N trainings in parallel (use <= number of CPU cores). Everything is
# resumable: finished runs are skipped, so you can stop and restart.
set -euo pipefail

CKPT=${CKPT:-final.pt}          # your existing 1M-step checkpoint (seed 0)

# 1) Failure analysis + OOD/preset robustness on the existing checkpoint (minutes)
python -m experiments.failure_analysis --ckpt "$CKPT" --seeds 100
python -m experiments.eval_ood --ckpt "$CKPT" --seeds 30

# 2) Reuse the existing seed-0 run as part of the multi-seed set:
#    mkdir -p runs/exp/full_1000k/seed0
#    cp final.pt runs/exp/full_1000k/seed0/final.pt
#    cp metrics.csv runs/exp/full_1000k/seed0/metrics.csv      # the metrics.csv from your repo root
mkdir -p runs/exp/full_1000k/seed0
cp -n "$CKPT" runs/exp/full_1000k/seed0/final.pt
cp -n metrics.csv runs/exp/full_1000k/seed0/metrics.csv

# 3) Two more full-budget seeds (~4 CPU-hours total; ~2 h wall with --jobs 2)
python -m experiments.train_runs --experiments full --seeds 1 2 --steps 1000000 --jobs 2

# 4) Reward ablations + a control at a reduced budget: 5 experiments x 2 seeds x 300k
#    (~6 CPU-hours total; ~1.5 h wall with --jobs 4). The control ("full" at 300k) uses the
#    same budget, so ablations are compared against it, not against the 1M runs.
python -m experiments.train_runs \
    --experiments full no_dup_penalty no_speed_bonus no_hazard_reward no_collision_penalty \
    --seeds 0 1 --steps 300000 --jobs 4

# 5) Optional hyperparameter sensitivity at the same reduced budget
# python -m experiments.train_runs --experiments lr_1e-4 lr_1e-3 entropy_0.05 entropy_0.0 \
#     --seeds 0 1 --steps 300000 --jobs 4

# 6) Robustness with all three 1M-step checkpoints, then tables and figures
python -m experiments.eval_ood --ckpt runs/exp/full_1000k/seed*/final.pt --seeds 100 --out results/ood_3seeds
python -m experiments.aggregate --root runs/exp --only 1000k --out results/seeds
python -m experiments.aggregate --root runs/exp --only 300k  --out results/ablations
