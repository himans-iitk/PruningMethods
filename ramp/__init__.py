"""RAMP — Recoverability-Aware Mask Pruning.

A compensator-coupled pruner for LLMs. Unlike Wanda (which asks "which weight
contributes least?"), RAMP asks "which weight is most redundant given a
RestoreLCC-style recovery mechanism?" — and closes the loop so the compensator's
residual feeds back into the next pruning decision.

Public surface:
    Compensator                 — RestoreLCC lost-component compensator + subspace
    wanda_score, global_mask    — baselines / selection
    ramp_single_shot            — one-shot recoverability-aware pruning
    JointPruner                 — the iterative closed-loop algorithm
    theory.*                    — sequential-vs-joint & alignment diagnostics
"""

from ramp.baselines import global_mask, magnitude_score, per_row_mask, wanda_score
from ramp.compensator import Compensator
from ramp.joint_prune import JointPruner, JointPruneResult
from ramp.recoverability import (
    operational_unrecoverability,
    ramp_single_shot,
    recoverability_score,
    recoverable_fraction,
)

__all__ = [
    "Compensator",
    "wanda_score",
    "magnitude_score",
    "global_mask",
    "per_row_mask",
    "recoverability_score",
    "recoverable_fraction",
    "operational_unrecoverability",
    "ramp_single_shot",
    "JointPruner",
    "JointPruneResult",
]

__version__ = "0.1.0"
