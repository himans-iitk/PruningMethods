"""Synthetic redundancy problems where RAMP provably beats Wanda.

The layer ``Z = X W^T`` is *dense* so that pruning at a moderate sparsity (50-65%)
forces a genuine weight-budget tradeoff. Inputs have one constant DC feature
(column 0 = 1) and many zero-mean varying features.

  * Every row carries real, zero-mean *varying* computation (moderate weights on
    the varying features). This is the information the layer actually transmits;
    its loss is sample-varying, so a constant compensator cannot recover it.
  * **Recoverable rows** additionally carry a *large weight on the DC feature*.
    That contribution is constant across samples, so a constant compensator
    absorbs it exactly once pruned — yet its Wanda score ``|W| * ||x_DC||`` is the
    largest in the matrix, so Wanda spends precious keep-budget on it and is
    forced to drop varying weights elsewhere.

RAMP scores the DC weights by their *variance* (≈ 0), prunes them, and reallocates
the freed budget to varying weights. After fitting the same compensator to both
masks, RAMP's compensated reconstruction and task error are strictly lower.

The single knob that drives the effect is ``dc_weight`` (the large DC magnitude)
relative to ``vary_weight`` (the moderate varying magnitude).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SyntheticProblem:
    """A generated dense layer plus ground-truth recoverability labels.

    Attributes:
        X:                ``(N, d_in)`` inputs; column 0 is the constant DC feature.
        W:                ``(d_out, d_in)`` dense weights (``Z = X W^T``).
        Z:                ``(N, d_out)`` dense output (cached).
        recoverable_rows: rows carrying a large DC (recoverable) weight.
        readout:          ``(d_out,)`` task head; ``task = Z @ readout``.
        dc_feature:       index of the constant input feature (0).
    """

    X: torch.Tensor
    W: torch.Tensor
    Z: torch.Tensor
    recoverable_rows: torch.Tensor
    readout: torch.Tensor
    dc_feature: int = 0
    n_dc_feats: int = 1

    def dense_output(self) -> torch.Tensor:
        return self.X.float() @ self.W.float().T

    def task_target(self) -> torch.Tensor:
        """Downstream scalar target ``t = Z_dense @ readout`` (per sample)."""
        return self.dense_output() @ self.readout.float()

    def dc_mask(self) -> torch.Tensor:
        """Boolean ``(d_out, d_in)`` marking the large recoverable DC weights."""
        m = torch.zeros_like(self.W, dtype=torch.bool)
        m[self.recoverable_rows.unsqueeze(1),
          torch.arange(self.n_dc_feats).unsqueeze(0)] = True
        return m


def make_redundant_problem(
    n_samples: int = 512,
    d_in: int = 64,
    d_out: int = 48,
    n_recoverable: int = 16,
    n_dc_feats: int = 8,
    dc_weight: float = 4.0,
    vary_weight: float = 1.0,
    seed: int = 0,
) -> SyntheticProblem:
    """Build a dense :class:`SyntheticProblem` with recoverable DC weights.

    The first ``n_dc_feats`` input features are constant (DC); the rest are
    zero-mean varying. Every row carries dense varying computation. The
    ``n_recoverable`` recoverable rows additionally place a *large* weight
    (``dc_weight``) on each of the ``n_dc_feats`` DC features — so a recoverable
    row contributes ``n_dc_feats`` high-Wanda-score weights whose entire
    contribution is constant and a compensator absorbs exactly. Wanda spends
    ``n_recoverable * n_dc_feats`` keep-slots on them; RAMP frees every one of
    those slots for varying weights. ``dc_weight > vary_weight`` is the gap RAMP
    exploits; ``n_dc_feats`` controls how much budget Wanda wastes.
    """
    g = torch.Generator().manual_seed(seed)
    assert n_dc_feats < d_in, "need at least one varying feature"

    X = torch.randn(n_samples, d_in, generator=g)
    X[:, :n_dc_feats] = 1.0                         # constant DC features

    # Dense zero-mean varying computation on the varying features only.
    W = vary_weight * torch.randn(d_out, d_in, generator=g) / (d_in ** 0.5)
    W[:, :n_dc_feats] = 0.0

    rows = torch.randperm(d_out, generator=g)
    recoverable_rows = rows[:n_recoverable].clone()
    signs = torch.where(
        torch.rand(n_recoverable, n_dc_feats, generator=g) > 0.5, 1.0, -1.0)
    W[recoverable_rows.unsqueeze(1),
      torch.arange(n_dc_feats).unsqueeze(0)] = dc_weight * signs

    Z = X @ W.T

    # Task reads every coordinate's varying output; the DC contribution is a
    # constant offset the compensator restores, so the task depends on keeping
    # the varying weights — exactly what RAMP protects.
    readout = torch.randn(d_out, generator=g)

    return SyntheticProblem(
        X=X, W=W, Z=Z, recoverable_rows=recoverable_rows,
        readout=readout, dc_feature=0, n_dc_feats=n_dc_feats,
    )
