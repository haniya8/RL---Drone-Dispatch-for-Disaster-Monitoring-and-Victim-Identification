"""MAPPO training: shared actor + centralized critic (Member 3).

Public pieces::

    from drone_rl.training import TrainConfig, MAPPO, train, MappoPolicy

``MappoPolicy`` plugs a trained actor into Member 4's ``drone_rl.eval`` harness.
Importing this package pulls in torch; keep env/eval imports torch-free.

``train``/``make_env`` live in :mod:`drone_rl.training.train` and are imported
from there directly (not re-exported here) so ``python -m drone_rl.training.train``
does not double-import that module.
"""
from drone_rl.training.config import TrainConfig
from drone_rl.training.mappo import MAPPO
from drone_rl.training.policy import MappoPolicy

__all__ = ["TrainConfig", "MAPPO", "MappoPolicy"]
