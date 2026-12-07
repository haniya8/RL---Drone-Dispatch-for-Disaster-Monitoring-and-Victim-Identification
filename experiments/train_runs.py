"""Multi-seed training + reward / hyperparameter ablations, with evaluation.

Closes the rubric items: multiple runs with variability, reward-function
component ablations, hyperparameter sensitivity.

Each run is  <root>/<experiment>_<steps/1000>k/seed<k>/  holding train.yaml,
env.yaml (when rewards are overridden), train.log, metrics.csv, final.pt and
eval.json (greedy MAPPO on the test seeds, evaluated with the DEFAULT reward so
`return` is comparable across ablations; the other metrics do not depend on
reward weights).

Resumable: a run whose final.pt exists is not retrained; an existing eval.json
is not recomputed (use --force-eval).

Usage (from the repo root):
    # 2 more seeds of the full model at 1M steps (seed 0 = your existing run, see run_all.sh)
    python -m experiments.train_runs --experiments full --seeds 1 2 --steps 1000000 --jobs 2

    # reward ablations + hyperparameters at a reduced budget
    python -m experiments.train_runs --experiments full no_dup_penalty no_speed_bonus \\
        no_hazard_reward no_collision_penalty --seeds 0 1 --steps 300000 --jobs 4

    python -m experiments.train_runs --list          # show experiment names
    python -m experiments.train_runs ... --dry-run   # print commands only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.common import load_cfg, load_mappo, save_json, strip_logs

# name -> {"reward": {weight overrides}, "train": {TrainConfig overrides}}
EXPERIMENTS: dict[str, dict] = {
    "full": {},
    # --- reward-component ablations (keys of drone_rl.obs_reward.reward.W) ---
    "no_dup_penalty": {"reward": {"duplicate_cell": 0.0}},
    "no_speed_bonus": {"reward": {"victim_reported_fast_bonus": 0.0}},
    "no_hazard_reward": {"reward": {"hazard_reported_new": 0.0,
                                    "hazard_reported_update": 0.0,
                                    "hazard_detected": 0.0}},
    "no_collision_penalty": {"reward": {"collision": 0.0}},
    "no_battery_shaping": {"reward": {"low_battery_return": 0.0,
                                      "battery_spent": 0.0}},
    "no_pending_delay": {"reward": {"pending_delay": 0.0}},
    # --- penalise early team death directly (EnvConfig.early_end_penalty, per unflown step) ---
    "earlyend_0.5": {"env": {"early_end_penalty": 0.5}},
    "earlyend_1.0": {"env": {"early_end_penalty": 1.0}},
    # --- safe-return action mask: drones can never strand themselves (EnvConfig flag) ---
    # Evaluated WITH the mask too (the policy is trained and deployed under it).
    "safe_return": {"env": {"safe_return_mask": True}},
    # --- hyperparameter sensitivity (TrainConfig fields) ---
    "lr_1e-4": {"train": {"lr": 1e-4}},
    "lr_1e-3": {"train": {"lr": 1e-3}},
    "entropy_0.05": {"train": {"entropy_coef": 0.05}},
    "entropy_0.0": {"train": {"entropy_coef": 0.0}},
}


def _validate() -> None:
    from drone_rl.obs_reward.reward import W
    for name, spec in EXPERIMENTS.items():
        for k in spec.get("reward", {}):
            if k not in W:
                raise KeyError(f"{name}: unknown reward weight {k!r}")


def run_dir(root: Path, exp: str, steps: int, seed: int) -> Path:
    return root / f"{exp}_{steps // 1000}k" / f"seed{seed}"


def prepare(rd: Path, exp: str, args) -> list[str]:
    """Write the per-run YAMLs and return the training command."""
    import yaml
    rd.mkdir(parents=True, exist_ok=True)
    spec = EXPERIMENTS[exp]

    with open(args.train_config, "r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f) or {}
    tcfg.update(spec.get("train", {}))
    with open(rd / "train.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(tcfg, f)

    env_cfg_path = args.env_config
    if spec.get("reward") or spec.get("env"):
        env = {}
        if args.env_config:
            with open(args.env_config, "r", encoding="utf-8") as f:
                env = yaml.safe_load(f) or {}
        if spec.get("reward"):
            env["reward_weights"] = dict(spec["reward"])
        env.update(spec.get("env", {}))
        env_cfg_path = str(rd / "env.yaml")
        with open(env_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(env, f)

    cmd = [sys.executable, "-m", "drone_rl.training.train",
           "--config", str(rd / "train.yaml"),
           "--total-env-steps", str(args.steps),
           "--seed", str(args_seed(rd)),
           "--log-dir", str(rd),
           "--device", args.device]
    if env_cfg_path:
        cmd += ["--env-config", env_cfg_path]
    return cmd


def args_seed(rd: Path) -> int:
    return int(rd.name.replace("seed", ""))


def train_one(rd: Path, cmd: list[str]) -> str:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(rd / "train.log", "w", encoding="utf-8") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return f"{rd}: {'ok' if rc == 0 else f'FAILED (rc={rc}, see train.log)'}"


def eval_overrides(rd: Path) -> dict:
    """EnvConfig overrides that must also apply at evaluation (env-design changes such as
    the safe-return mask). Reward changes and early_end_penalty are NOT applied, so that
    `return` stays comparable across experiments."""
    name = rd.parent.name.rsplit("_", 1)[0]
    spec = EXPERIMENTS.get(name, {})
    return {k: v for k, v in spec.get("env", {}).items() if k != "early_end_penalty"}


def evaluate_run(rd: Path, args) -> None:
    from drone_rl.eval import aggregate, evaluate
    from drone_rl.eval.seeds import test
    out = rd / "eval.json"
    if out.exists() and not args.force_eval:
        return
    cfg = load_cfg(args.env_config)  # default reward weights for every run
    ov = eval_overrides(rd)
    if ov:
        cfg = cfg.replace(**ov)
    pol = load_mappo(rd / "final.pt", cfg, args.device)
    eps = strip_logs(evaluate(cfg, pol, test(args.eval_seeds)))
    save_json({"aggregate": aggregate(eps), "episodes": eps,
               "eval_seeds": args.eval_seeds}, out)
    print(f"evaluated {rd}", flush=True)


def evaluate_baselines(root: Path, args) -> None:
    from drone_rl.baselines import make_baseline
    from drone_rl.eval import aggregate, evaluate
    from drone_rl.eval.seeds import test
    out = root / "baselines_eval.json"
    if out.exists() and not args.force_eval:
        return
    cfg = load_cfg(args.env_config)
    res = {}
    for name in ("random", "coverage", "nearest", "heuristic"):
        eps = strip_logs(evaluate(cfg, make_baseline(name), test(args.eval_seeds)))
        res[name] = {"aggregate": aggregate(eps), "episodes": eps}
        print(f"evaluated baseline {name}", flush=True)
    save_json(res, out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", default=["full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--jobs", type=int, default=1, help="Parallel training processes.")
    p.add_argument("--device", default="cpu",
                   help="cpu is usually best for parallel jobs; the env loop is CPU-bound.")
    p.add_argument("--root", default="runs/exp")
    p.add_argument("--train-config", default="configs/train_small.yaml")
    p.add_argument("--env-config", default=None,
                   help="Base EnvConfig YAML (default: built-in small).")
    p.add_argument("--eval-seeds", type=int, default=50)
    p.add_argument("--force-eval", action="store_true")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--eval-only", action="store_true", help="Skip training.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args(argv)

    if args.list:
        for n, s in EXPERIMENTS.items():
            print(f"{n:<22} {s or '(default reward + hyperparameters)'}")
        return
    unknown = [e for e in args.experiments if e not in EXPERIMENTS]
    if unknown:
        sys.exit(f"unknown experiment(s): {unknown}; use --list")
    _validate()
    if not Path(args.train_config).exists():
        sys.exit(f"{args.train_config} not found - run from the repo root")

    root = Path(args.root)
    todo, runs = [], []
    for exp in args.experiments:
        for seed in args.seeds:
            rd = run_dir(root, exp, args.steps, seed)
            runs.append(rd)
            if (rd / "final.pt").exists():
                print(f"skip training (final.pt exists): {rd}")
                continue
            cmd = prepare(rd, exp, args)
            if args.dry_run:
                print(" ".join(cmd))
            elif not args.eval_only:
                todo.append((rd, cmd))
    if args.dry_run:
        return

    if todo:
        print(f"training {len(todo)} run(s), {args.jobs} at a time ...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            for msg in ex.map(lambda t: train_one(*t), todo):
                print(msg, flush=True)

    for rd in runs:
        if (rd / "final.pt").exists():
            evaluate_run(rd, args)
        else:
            print(f"no final.pt, cannot evaluate: {rd}")
    if not args.no_baselines:
        evaluate_baselines(root, args)
    print("done. next: python -m experiments.aggregate --root", root)


if __name__ == "__main__":
    main()
