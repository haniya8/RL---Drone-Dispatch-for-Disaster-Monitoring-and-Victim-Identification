"""Shared simulation state and constants (env_spec.md sections 2-3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Terrain values
OPEN, BLOCKED_ROAD, RUBBLE = 0, 1, 2

# Actions
NORTH, SOUTH, EAST, WEST, SCAN, REPORT, RECHARGE = range(7)
N_ACTIONS = 7
MOVE_DELTAS = {NORTH: (-1, 0), SOUTH: (1, 0), EAST: (0, 1), WEST: (0, -1)}

# Drone status
ACTIVE, DEPLETED = 0, 1

# Detection kinds
KINDS = ("victim", "fire", "flood", "blocked_road", "rubble")


@dataclass
class Detection:
    kind: str
    cell: tuple
    confidence: float
    detect_step: int
    victim_id: Optional[int] = None  # None for non-victims and for false positives


@dataclass
class Victim:
    id: int
    pos: tuple
    detected_step: Optional[int] = None
    reported_step: Optional[int] = None


@dataclass
class Drone:
    name: str
    pos: tuple
    battery: float
    seen: np.ndarray  # bool HxW, cells this drone has sensed
    status: int = ACTIVE
    pending: list = field(default_factory=list)  # list[Detection]
    last_sense_radius: int = 1


@dataclass
class State:
    cfg: object
    rng: np.random.Generator
    map_seed: int
    map_family: str
    t: int
    terrain: np.ndarray  # int8 HxW
    stations: np.ndarray  # bool HxW
    station_list: list
    fire: np.ndarray  # bool HxW
    flood: np.ndarray  # bool HxW
    victims: list
    drones: dict
    visit_step: np.ndarray  # int HxW, -1 = never
    visit_agent: np.ndarray  # int HxW, -1 = never
    cc: object  # CommandCenter
    events: list = field(default_factory=list)
    battery_spent: dict = field(default_factory=dict)
    # hazard-model fields (set by reset; hazards.dynamics tolerates None for hand-built states)
    burned: object = None  # bool HxW, cells that have burned out (cannot reignite)
    elevation: object = None  # float HxW in [0,1]
    wind: object = None  # unit vector (drow, dcol) the wind blows towards
