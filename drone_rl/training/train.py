"""MAPPO training loop, CSV logging, and checkpoints (Member 3).

Run::

    python -m drone_rl.training.train                      # default small config
    python -m drone_rl.training.train --total-env-steps 50000 --log-dir runs/exp1
    python -m drone_rl.training.train --config configs/train_small.yaml

Device-agnostic (CPU locally for smoke tests, GPU on Colab for the long run).
The CSV written to ``<log_dir>/metrics.csv`` feeds Member 4's training-curve
plots; checkpoints land in ``<log_dir>/`` and load via
:meth:`MappoPolicy.from_checkpoint` for evaluation.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch

from drone_rl.env.config import EnvConfig
from drone_rl.env.drone_env import DroneEnv
from drone_rl.training.config import TrainConfig
from drone_rl.training.mappo import MAPPO, resolve_device
from drone_rl.training.rollout import RolloutWorker

_CSV_FIELDS = ["update", "env_steps", "episodes", "ep_return_mean",
               "ep_len_mean", "policy_loss", "value_loss", "entropy",
               "approx_kl", "clip_frac", "eval_return", "eval_report_rate"]


def make_env(env_config: str | None) -> DroneEnv:
    cfg = EnvConfig.from_yaml(env_config) if env_config else EnvConfig()
    return DroneEnv(cfg)


def _quick_eval(learner: MAPPO, env_config: str | None, n_seeds: int) -> dict:
    """Greedy evaluation of the current actor on the first ``n_seeds`` val seeds."""
    from drone_rl.eval import aggregate, evaluate, val
    from drone_rl.training.policy import MappoPolicy
    pol = MappoPolicy(learner.actor, learner.device, deterministic=True)
    cfg = EnvConfig.from_yaml(env_config) if env_config else EnvConfig()
    eps = evaluate(cfg, pol, val(n_seeds))
    agg = aggregate(eps)
    return {"eval_return": agg.get("return", {}).get("mean", float("nan")),
            "eval_report_rate": agg.get("victim_report_rate", {}).get("mean", float("nan"))}


def train(tcfg: TrainConfig) -> str:
    device = resolve_device(tcfg.device)
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    env = make_env(tcfg.env_config)
    learner = MAPPO(env, tcfg, device)
    worker = RolloutWorker(env, learner, tcfg, seed=tcfg.seed)

    os.makedirs(tcfg.log_dir, exist_ok=True)
    csv_path = os.path.join(tcfg.log_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, _CSV_FIELDS).writeheader()

    n_updates = max(1, tcfg.total_env_steps // tcfg.rollout_steps)
    print(f"[mappo] device={device} updates={n_updates} "
          f"rollout={tcfg.rollout_steps} agents={learner.n_agents}")

    env_steps = 0
    start = time.time()
    final_path = os.path.join(tcfg.log_dir, "final.pt")
    for update in range(1, n_updates + 1):
        batch, rstats = worker.collect(tcfg.rollout_steps)
        env_steps += tcfg.rollout_steps
        ustats = learner.update(batch)

        row = {"update": update, "env_steps": env_steps,
               "episodes": rstats["episodes"],
               "ep_return_mean": rstats["ep_return_mean"],
               "ep_len_mean": rstats["ep_len_mean"],
               **{k: ustats[k] for k in
                  ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")},
               "eval_return": "", "eval_report_rate": ""}

        if tcfg.eval_interval and update % tcfg.eval_interval == 0:
            row.update(_quick_eval(learner, tcfg.env_config, tcfg.eval_seeds))

        if update % tcfg.log_interval == 0:
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, _CSV_FIELDS).writerow(row)
            fps = int(env_steps / max(time.time() - start, 1e-9))
            ret = row["ep_return_mean"]
            ret_s = f"{ret:.1f}" if ret == ret else "n/a"  # nan check
            print(f"[{update}/{n_updates}] steps={env_steps} "
                  f"ep_return={ret_s} ent={ustats['entropy']:.3f} "
                  f"kl={ustats['approx_kl']:.4f} fps={fps}")

        if tcfg.checkpoint_interval and update % tcfg.checkpoint_interval == 0:
            learner.save(os.path.join(tcfg.log_dir, f"ckpt_{update}.pt"),
                         extra={"update": update, "env_steps": env_steps})

    learner.save(final_path, extra={"update": n_updates, "env_steps": env_steps})
    print(f"[mappo] done in {time.time() - start:.1f}s -> {final_path}")
    return final_path


def _parse(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser(description="Train MAPPO on the drone env.")
    p.add_argument("--config", help="TrainConfig YAML.")
    p.add_argument("--env-config", help="EnvConfig YAML (default: built-in small).")
    p.add_argument("--total-env-steps", type=int)
    p.add_argument("--rollout-steps", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--log-dir")
    p.add_argument("--seed", type=int)
    p.add_argument("--eval-interval", type=int)
    p.add_argument("--checkpoint-interval", type=int)
    args = p.parse_args(argv)

    tcfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    over = {
        "env_config": args.env_config, "total_env_steps": args.total_env_steps,
        "rollout_steps": args.rollout_steps, "device": args.device,
        "log_dir": args.log_dir, "seed": args.seed,
        "eval_interval": args.eval_interval,
        "checkpoint_interval": args.checkpoint_interval,
    }
    return tcfg.replace(**{k: v for k, v in over.items() if v is not None})


def main(argv=None) -> None:
    train(_parse(argv))


if __name__ == "__main__":
    main()
