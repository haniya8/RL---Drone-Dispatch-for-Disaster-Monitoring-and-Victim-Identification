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
print(format_table(run_ood(ood_variants(cfg, n_seeds=30), make_baseline("heuristic"))))