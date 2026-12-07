"""Environment configuration (env_spec.md section 11)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

# Fixed seed split (env_spec.md section 12). Never change.
TRAIN_SEEDS = (0, 999)
VAL_SEEDS = (1000, 1099)
TEST_SEEDS = (2000, 2099)


@dataclass
class EnvConfig:
    # World
    grid_h: int = 16
    grid_w: int = 16
    n_drones: int = 3
    n_stations: int = 2
    n_victims: int = 8
    max_steps: int = 200
    max_drones: int = 8  # critic state is padded to this many drones

    # Battery
    battery_capacity: float = 40.0
    move_cost: float = 1.0
    scan_cost: float = 1.2
    report_cost: float = 0.5
    idle_cost: float = 0.2
    recharge_rate: float = 8.0

    # Observation
    obs_radius: int = 3
    state_grid: int = 16
    age_norm: float = 50.0
    refresh_age: int = 20  # fire/flood info older than this may be re-reported
    dup_window: int = 10    # how recent a visit has to be for flying over a cell again to count as duplicate coverage.

    # Sensing (Member 4 may replace the model)
    sense_radius_passive: int = 1
    sense_radius_scan: int = 2
    detect_prob_passive: float = 0.5
    detect_prob_scan: float = 0.95
    rubble_occlusion: float = 0.4
    false_positive_rate: float = 0.02

    # Hazards / scenario
    hazard_mode: str = "both"  # "both" | "fire" | "flood"
    incident_density: float = 0.08
    fire_spread_rate: float = 0.05
    flood_spread_rate: float = 0.03
    # fire: wind biases spread downwind, rubble burns more readily, roads act as firebreaks,
    # and a burning cell burns out after about fire_burn_time steps (then cannot reignite)
    wind_strength: float = 0.5
    fire_burn_time: float = 40.0
    fire_rubble_boost: float = 1.5
    fire_road_damping: float = 0.4
    # flood: water runs downhill (elevation field) and slowly recedes from high ground
    flood_slope_gain: float = 6.0
    flood_recede_rate: float = 0.04
    severity: float = 1.0
    victim_rubble_bias: float = 0.6

    # Reward (Member 2). reward_weights overrides entries of
    # drone_rl.obs_reward.reward.W, e.g. {"duplicate_cell": 0.0} for ablations.
    reward_weights: dict = field(default_factory=dict)
    low_battery_frac: float = 0.25  # at or below this battery fraction a drone counts as low

    # Misc
    seed: int = 0
    record: bool = False
    end_when_all_reported: bool = False
    # Extra penalty (per unflown step, summed over the team) charged when every drone is
    # depleted before the time limit. 0 = off (original behaviour). Added because the
    # learned policy otherwise gains return by letting all drones die early.
    early_end_penalty: float = 0.0
    # Safe-return action mask (off by default = original behaviour). When on, an action is
    # masked if it would leave less battery than the straight-line trip back to the nearest
    # station plus `safe_return_margin`. Moves are 1 cell/step on an open grid, so the L1
    # distance is the exact return cost. Used because the agent never learned to recharge.
    safe_return_mask: bool = False
    safe_return_margin: float = 2.0

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "EnvConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        data.update(overrides)
        return cls(**data)

    def replace(self, **kw) -> "EnvConfig":
        return dataclasses.replace(self, **kw)

    def validate(self) -> None:
        if self.n_drones > self.max_drones:
            raise ValueError("n_drones must be <= max_drones")
        if self.hazard_mode not in ("both", "fire", "flood"):
            raise ValueError("hazard_mode must be 'both', 'fire' or 'flood'")
        if self.n_stations < 1:
            raise ValueError("need at least one charging station")
        if self.grid_h * self.grid_w < self.n_stations + self.n_victims:
            raise ValueError("grid too small for stations + victims")
