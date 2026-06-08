"""Contribution 1 — the Recoverability Score.

Part 2 of the design: *a weight's true importance is not how much it contributes
to the output, but how much of that contribution a compensator cannot
reconstruct from the surviving weights.*

Deriving the score. Pruning a single weight ``W_rj`` removes, from output
coordinate ``r``, the rank-1 activation ``L = w_rj * X_:,j`` (an N-vector living
in coordinate ``r``). A RestoreLCC compensator adds a *constant* vector ``c``, so
it can only cancel the part of ``L`` that is constant across samples — its mean —
and only along the directions its rank-K subspace ``V`` reaches. The unrecoverable
energy of that contribution is therefore

    ||L||^2 - (recoverable part)
        = w_rj^2 * ( E[x_j^2] - rho_r * E[x_j]^2 ) * N

where ``rho_r = ||P_V e_r||^2 in [0, 1]`` is the fraction of coordinate ``r`` the
compensator can place a constant into (``rho_r = 1`` for a free bias). Taking the
square root gives the **recoverability score**

    S_RAMP(W_rj) = |W_rj| * sqrt( E[x_j^2] - rho_r * E[x_j]^2 )_+       (Eq. RAMP-1)

Read off the limits:
  * ``rho_r = 0`` (no compensator)         -> ``|W| sqrt(E[x^2])`` = **Wanda**.
  * column ``j`` zero-mean (``E[x_j]=0``)  -> ``|W| sqrt(E[x^2])``, full Wanda
        importance: a varying contribution is *never* discounted, however
        recoverable the coordinate — the compensator cannot track it.
  * ``rho_r = 1`` (free bias)              -> ``|W| * std(x_j)``: only the
        *variance* of the contribution is unrecoverable; a pure-DC weight
        (``std = 0``) scores 0 and is free to prune even when Wanda ranks it top.

So RAMP is Wanda with ``E[x_j^2]`` (the contribution's mean-square) replaced by
its compensator-residual variance. Selection is *global* (rows compete) so the
per-coordinate ``rho_r`` actually changes which weights survive.
"""

from __future__ import annotations

import torch

from ramp.baselines import global_mask, input_column_norms, wanda_score
from ramp.compensator import Compensator


def apply_mask(W: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return ``W`` with pruned entries zeroed (``mask`` True = keep)."""
    return W.float() * mask.to(W.dtype)


def pruned_output(X: torch.Tensor, W: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    """``Z_pruned = X (W ⊙ mask)^T``."""
    return X.float() @ apply_mask(W, mask).T


def recoverable_fraction(V: torch.Tensor, d_out: int,
                         free_bias: bool = False) -> torch.Tensor:
    """``rho_r = ||P_V e_r||^2 in [0, 1]`` per output coordinate.

    With ``free_bias`` the compensator can place a constant in *every*
    coordinate, so ``rho == 1`` everywhere. Otherwise it is the squared row-norm
    of the orthonormal subspace basis ``V`` (d_out, K).
    """
    if free_bias:
        return torch.ones(d_out, dtype=torch.float32,
                          device=V.device if V is not None else None)
    if V is None or V.numel() == 0 or V.shape[1] == 0:
        return torch.zeros(d_out, dtype=torch.float32)
    return (V.float() ** 2).sum(dim=1).clamp(0.0, 1.0)


def recoverability_score(W: torch.Tensor, X: torch.Tensor,
                         rho: torch.Tensor) -> torch.Tensor:
    """RAMP score (Eq. RAMP-1): ``|W_rj| sqrt(E[x_j^2] - rho_r E[x_j]^2)_+``."""
    X = X.float()
    Ex2 = X.pow(2).mean(dim=0)                     # (d_in,)
    Ex = X.mean(dim=0)                             # (d_in,)
    # var_term[r, j] = E[x_j^2] - rho_r * E[x_j]^2  (>= 0)
    var_term = Ex2.unsqueeze(0) - rho.float().unsqueeze(1) * Ex.pow(2).unsqueeze(0)
    return W.float().abs() * var_term.clamp(min=0.0).sqrt()


def operational_unrecoverability(dZ: torch.Tensor, comp: Compensator,
                                 eps: float = 1e-12) -> torch.Tensor:
    """Per-coordinate residual fraction left by the *fitted* compensator.

    ``U_r = sqrt( mean_t (dZ - c)[:,r]^2 / mean_t dZ[:,r]^2 )`` in [0, 1].
    A diagnostic (used by :mod:`ramp.theory`); the score above uses the
    closed-form variance term instead.
    """
    dZ = dZ.float()
    num = comp.residual(dZ).pow(2).mean(dim=0)
    den = dZ.pow(2).mean(dim=0)
    U = (num / (den + eps)).sqrt()
    U[den <= eps] = 0.0
    return U.clamp(0.0, 1.0)


def fit_reference_compensator(W: torch.Tensor, X: torch.Tensor,
                              reference_mask: torch.Tensor, rank: int,
                              include_bias: bool = False
                              ) -> tuple[Compensator, torch.Tensor]:
    """Fit a compensator on the activation loss of a *reference* pruning.

    RestoreLCC's own pipeline (prune, then SVD the loss): yields the subspace
    ``V`` and constant ``c`` the recoverability score is measured against.
    Returns ``(compensator, dZ)``.
    """
    Z_dense = X.float() @ W.float().T
    dZ = Z_dense - pruned_output(X, W, reference_mask)
    comp = Compensator(rank=rank, include_bias=include_bias).fit(dZ)
    return comp, dZ


def ramp_single_shot(
    W: torch.Tensor,
    X: torch.Tensor,
    sparsity: float,
    rank: int = 16,
    free_bias: bool = True,
) -> dict:
    """One-shot RAMP: reference-prune with Wanda, derive ``rho``, reallocate.

    Steps:
      1. Reference Wanda mask at the target sparsity (RestoreLCC's prune step).
      2. Fit the compensator on that mask's activation loss -> subspace ``V``.
      3. ``rho_r`` from ``V`` (or 1 everywhere if ``free_bias``).
      4. RAMP score (Eq. RAMP-1) -> fresh *global* mask at the same sparsity.

    Returns a dict with the chosen ``mask``, the ``compensator`` re-fit on it,
    the ``rho`` vector, and diagnostic norms. With ``free_bias`` the score is the
    pure variance form ``|W| std(x_j)`` and ``V`` is used only for the compensator.
    """
    W = W.float()
    X = X.float()
    d_out = W.shape[0]

    ref_mask = global_mask(wanda_score(W, X), sparsity)
    comp_ref, _ = fit_reference_compensator(
        W, X, ref_mask, rank=rank, include_bias=free_bias)
    rho = recoverable_fraction(comp_ref.subspace, d_out, free_bias=free_bias)

    score = recoverability_score(W, X, rho)
    mask = global_mask(score, sparsity)

    comp, dZ = fit_reference_compensator(
        W, X, mask, rank=rank, include_bias=free_bias)
    return {
        "mask": mask,
        "reference_mask": ref_mask,
        "compensator": comp,
        "rho": rho,
        "dZ": dZ,
        "recon_error": float(dZ.norm()),
        "recon_error_compensated": comp.residual_norm(dZ),
    }
