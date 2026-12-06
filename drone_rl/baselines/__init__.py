"""Non-learning baseline policies (Member 4).

The :class:`~drone_rl.baselines.base.Policy` interface here is the same seam the
trained MAPPO agent will implement, so :mod:`drone_rl.eval` evaluates baselines
and the learned policy through one harness.
"""
from drone_rl.baselines.base import Policy
from drone_rl.baselines.policies import (BASELINES, CoverageSweepPolicy,
                                          GreedyReporterPolicy, HeuristicPolicy,
                                          NearestUnexploredPolicy, RandomPolicy,
                                          make_baseline)

__all__ = [
    "Policy",
    "RandomPolicy",
    "GreedyReporterPolicy",
    "CoverageSweepPolicy",
    "NearestUnexploredPolicy",
    "HeuristicPolicy",
    "BASELINES",
    "make_baseline",
]
