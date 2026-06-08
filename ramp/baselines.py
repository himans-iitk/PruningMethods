"""Baseline importance scores and mask-selection rules.

Conventions (shared with the ``FWanda`` repo):
  * A linear maps ``x in R^{d_in}`` to ``y in R^{d_out}`` via ``y = x W^T`` with
    weight ``W`` of shape ``(d_out, d_in)``. Row ``i`` of ``W`` produces output
    coordinate ``i``; column ``j`` reads input feature ``j``.
  * A *score matrix* ``S`` has the same shape as ``W``; larger = more important.
  * A *keep-mask* is boolean, same shape, ``True`` = keep.

Wanda (Sun et al., ICLR 2024):  ``S_ij = |W_ij| * sqrt(E_t[x_j^2])``.
"""

from __future__ import annotations

import torch


def input_column_norms(X: torch.Tensor) -> torch.Tensor:
    """``sqrt(E_t[x_j^2])`` per input column j, from cached activations ``X``.

    ``X`` is ``(N, d_in)`` (flatten tokens/batch beforehand).
    """
    return X.float().pow(2).mean(dim=0).sqrt()


def wanda_score(W: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Wanda importance ``|W_ij| * sqrt(E[x_j^2])``  (shape == W)."""
    return W.float().abs() * input_column_norms(X).unsqueeze(0)


def magnitude_score(W: torch.Tensor) -> torch.Tensor:
    """Magnitude importance ``|W_ij|``."""
    return W.float().abs()


# --------------------------------------------------------------------------- #
# Mask selection
# --------------------------------------------------------------------------- #
def per_row_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Keep the top ``(1 - sparsity)`` fraction *within each row* (standard Wanda).

    A positive per-row multiplier on ``score`` cannot reorder weights inside a
    row, so RAMP's per-coordinate factor is inert here — use ``global_mask``.
    """
    d_out, d_in = score.shape
    keep = max(0, min(int(round(d_in * (1.0 - sparsity))), d_in))
    mask = torch.zeros_like(score, dtype=torch.bool)
    if keep > 0:
        _, idx = torch.topk(score, k=keep, dim=1)
        mask.scatter_(1, idx, True)
    return mask


def global_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Single matrix-wide threshold: keep the top ``(1 - sparsity)`` of all weights.

    Rows compete against one another, so a per-row factor (RAMP's coordinate
    unrecoverability, F-Wanda's Fisher term) genuinely changes which weights
    survive. This is RAMP's default selection rule.
    """
    d_out, d_in = score.shape
    numel = d_out * d_in
    k = int(round((1.0 - sparsity) * numel))
    if k >= numel:
        return torch.ones((d_out, d_in), dtype=torch.bool, device=score.device)
    mask = torch.zeros(numel, dtype=torch.bool, device=score.device)
    if k > 0:
        _, idx = torch.topk(score.flatten(), k)
        mask[idx] = True
    return mask.view(d_out, d_in)


def mask_from_keep_set(score: torch.Tensor, keep_indices: torch.Tensor,
                       shape) -> torch.Tensor:
    """Build a boolean mask of ``shape`` that is True at flat ``keep_indices``."""
    mask = torch.zeros(int(shape[0]) * int(shape[1]), dtype=torch.bool,
                       device=score.device)
    mask[keep_indices] = True
    return mask.view(*shape)


def sparsity_of(mask: torch.Tensor) -> float:
    """Fraction of zeros in a keep-mask."""
    return float((~mask).float().mean())
