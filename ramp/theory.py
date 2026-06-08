"""Contribution 3 — theory diagnostics (empirical, lightweight).

We do not attempt heavy theory here; we provide the *measurable* quantities the
analysis sketch (Part 8) refers to, so the claims can be checked on data:

  * ``sequential_vs_joint`` — the sequential prune-then-restore optimum is a
    feasible point of the joint problem, so ``L_joint* <= L_seq*``. We verify
    the inequality numerically at a given sparsity.

  * ``recoverability_alignment`` — the gap is governed by how aligned Wanda's
    importance is with the compensator subspace. We report the cosine between
    the per-coordinate Wanda mass and the recoverable indicator ``(1 - U)``;
    a value bounded away from 0 means Wanda is spending budget on recoverable
    coordinates, which is exactly the room RAMP exploits.

  * ``convergence_curve`` — block-coordinate descent at a fixed sparsity; the
    compensated error is non-increasing, the empirical analogue of the
    monotone-descent / stationary-point argument.
"""

from __future__ import annotations

import torch

from ramp.baselines import global_mask, wanda_score
from ramp.compensator import Compensator
from ramp.joint_prune import JointPruner
from ramp.recoverability import (
    operational_unrecoverability,
    pruned_output,
    ramp_single_shot,
)


def compensated_error(W: torch.Tensor, X: torch.Tensor, mask: torch.Tensor,
                      rank: int = 16, include_bias: bool = False) -> float:
    """Frobenius norm of ``Z_dense - Z_pruned - c`` for the best fitted ``c``."""
    Z_dense = X.float() @ W.float().T
    dZ = Z_dense - pruned_output(X, W, mask)
    comp = Compensator(rank=rank, include_bias=include_bias).fit(dZ)
    return comp.residual_norm(dZ)


def sequential_vs_joint(W: torch.Tensor, X: torch.Tensor, sparsity: float,
                        rank: int = 16, free_bias: bool = True) -> dict:
    """Compare sequential (Wanda+compensator) vs joint (RAMP) at one sparsity.

    Returns the two compensated errors and their gap; ``L_joint <= L_seq`` is
    expected to hold (up to the greedy approximation, a tiny tolerance).
    """
    seq_mask = global_mask(wanda_score(W, X), sparsity)
    L_seq = compensated_error(W, X, seq_mask, rank=rank, include_bias=free_bias)

    res = ramp_single_shot(W, X, sparsity, rank=rank, free_bias=free_bias)
    L_joint = res["recon_error_compensated"]

    return {
        "sparsity": sparsity,
        "L_seq": L_seq,
        "L_joint": L_joint,
        "gap": L_seq - L_joint,
        "joint_no_worse": L_joint <= L_seq + 1e-6,
    }


def recoverability_alignment(W: torch.Tensor, X: torch.Tensor, sparsity: float,
                             rank: int = 16, include_bias: bool = True) -> float:
    """Cosine between per-coordinate Wanda mass and the recoverable indicator.

    Large => Wanda concentrates importance on coordinates the compensator can
    recover (the gap RAMP closes). ``0`` => Wanda and the compensator are
    orthogonal and RAMP reduces to Wanda.
    """
    wscore = wanda_score(W, X)
    ref_mask = global_mask(wscore, sparsity)
    Z_dense = X.float() @ W.float().T
    dZ = Z_dense - pruned_output(X, W, ref_mask)
    comp = Compensator(rank=rank, include_bias=include_bias).fit(dZ)
    U = operational_unrecoverability(dZ, comp)        # (d_out,)

    wanda_mass = wscore.sum(dim=1)                    # per-coordinate importance
    recoverable = (1.0 - U)                           # per-coordinate recoverability
    a = wanda_mass / (wanda_mass.norm() + 1e-12)
    b = recoverable / (recoverable.norm() + 1e-12)
    return float((a @ b).clamp(-1.0, 1.0))


def convergence_curve(W: torch.Tensor, X: torch.Tensor, sparsity: float,
                      rank: int = 16, steps: int = 8,
                      free_bias: bool = True) -> list:
    """Compensated-error trajectory of fixed-sparsity coordinate descent."""
    jp = JointPruner(target_sparsity=sparsity, rank=rank, free_bias=free_bias)
    return jp.refine_at_fixed_sparsity(W, X, sparsity, steps=steps)
