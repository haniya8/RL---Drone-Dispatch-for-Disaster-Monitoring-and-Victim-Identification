"""CLI: evaluate the baselines and (optionally) save figures / a replay.

Examples::

    python -m drone_rl.eval                          # all baselines, 20 val seeds
    python -m drone_rl.eval --config configs/small.yaml --seeds 30
    python -m drone_rl.eval --split test --plots out/ --replay out/run.gif

The runner is policy-agnostic, so once Member 3 ships a trained agent it can be
evaluated the same way by importing it and adding it to the policy dict.
"""
from __future__ import annotations

import argparse
import os

from drone_rl.baselines import BASELINES, make_baseline
from drone_rl.env.config import EnvConfig
from drone_rl.eval import compare, format_table
from drone_rl.eval import seeds as seedlib


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate drone-dispatch baselines.")
    p.add_argument("--config", help="EnvConfig YAML (default: built-in small).")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--seeds", type=int, default=20, help="How many seeds to use.")
    p.add_argument("--baselines", nargs="*", default=list(BASELINES),
                   choices=list(BASELINES))
    p.add_argument("--plots", help="Directory to write comparison PNGs into.")
    p.add_argument("--replay", help="Path (.gif) for a recorded heuristic run.")
    args = p.parse_args(argv)

    cfg = EnvConfig.from_yaml(args.config) if args.config else EnvConfig()
    seeds = (seedlib.val if args.split == "val" else seedlib.test)(args.seeds)

    pols = {n: make_baseline(n) for n in args.baselines}
    res = compare(cfg, pols, seeds, collect_step_log=bool(args.plots))
    agg = {n: res[n]["aggregate"] for n in res}

    print(f"\n{len(seeds)} {args.split} seeds  |  config: "
          f"{args.config or 'default small'}\n")
    print(format_table(agg))

    if args.plots:
        from drone_rl.eval import plots
        os.makedirs(args.plots, exist_ok=True)
        plots.plot_metric_bars(
            agg, keys=["victim_report_rate", "coverage_fraction",
                       "mean_victim_delay", "duplicate_ratio", "return",
                       "collision"],
            save_path=os.path.join(args.plots, "baseline_comparison.png"))
        step_logs = {n: [ep["step_log"] for ep in res[n]["episodes"]]
                     for n in res}
        plots.plot_time_series(
            step_logs, "coverage_fraction",
            save_path=os.path.join(args.plots, "coverage_over_time.png"))
        print(f"\nwrote figures to {args.plots}/")

    if args.replay:
        from drone_rl.env.drone_env import DroneEnv
        from drone_rl.eval import replay
        from drone_rl.eval.runner import run_episode
        env = DroneEnv(cfg.replace(record=True))
        run_episode(env, make_baseline("heuristic"), seed=seeds[0])
        replay.animate(env.trajectory, replay.statics_from_env(env),
                       save_path=args.replay)
        print(f"wrote replay to {args.replay}")


if __name__ == "__main__":
    main()
