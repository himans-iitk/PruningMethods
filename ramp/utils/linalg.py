"""Linear-algebra primitives for RAMP.

Everything here works on the *output activation space* R^{d} of a pruned module
(an attention head's output, or any pruned linear's output). The compensator
of RestoreLCC (Feng et al., NeurIPS 2025) re-injects lost information that lives
in a low-dimensional subspace V of that space; RAMP's recoverability score is
defined relative to V. The two quantities a pruner needs from V are:

  * ``recoverable_subspace`` — the orthonormal basis V (top-K right singular
    vectors of the activation-loss matrix dZ = Z_dense - Z_pruned).
  * ``coordinate_unrecoverability`` — for each output coordinate j, how much of
    a contribution landing in coordinate j *cannot* be absorbed by V.

The second has a clean closed form. A scalar weight's contribution to the output
lands in a single output coordinate e_j (see ``ramp.recoverability`` for the
derivation), so its unrecoverable fraction is ``||P_{V^perp} e_j||_2`` where
``P_{V^perp} = I - V V^T``. Because ``||P_{V^perp} e_j||^2 = 1 - ||V[j, :]||^2``,
we never materialise the d x d projector — we just read row norms of V.
"""

from __future__ import annotations

import torch


def recoverable_subspace(dZ: torch.Tensor, rank: int,
                         center: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``rank`` right-singular subspace of the activation-loss matrix.

    Args:
        dZ:     ``(N, d)`` activation loss ``Z_dense - Z_pruned`` over N samples.
        rank:   number of principal directions K the compensator may express.
        center: if True, remove the per-coordinate mean before the SVD, so V
                captures *sample-to-sample variation* of the loss rather than
                its constant part. A constant compensator absorbs the mean
                exactly, so ``center=True`` models "what is left for the
                directional terms to fix". Default False matches RestoreLCC's
                Eq. 3, which decomposes the raw dZ.

    Returns:
        ``(V, s)`` where ``V`` is ``(d, K)`` orthonormal (columns are the
        directions v_i) and ``s`` is the ``(K,)`` vector of singular values
        (energy per direction). ``K = min(rank, N, d)``; ``rank <= 0`` yields
        an empty ``(d, 0)`` basis (no compensator — RAMP then reduces to Wanda).
    """
    d = dZ.shape[1]
    K = max(0, min(int(rank), dZ.shape[0], d))
    if K == 0:
        return dZ.new_zeros((d, 0)), dZ.new_zeros((0,))
    M = dZ.float()
    if center:
        M = M - M.mean(dim=0, keepdim=True)
    # Vh is (min(N,d), d); right singular vectors are its rows.
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    V = Vh[:K].T.contiguous()           # (d, K)
    return V, S[:K].contiguous()


def coordinate_unrecoverability(V: torch.Tensor, d: int | None = None,
                                eps: float = 1e-12) -> torch.Tensor:
    """Per-coordinate unrecoverable fraction ``U_j = ||P_{V^perp} e_j||_2``.

    ``U_j in [0, 1]``: 0 means coordinate j lies fully inside the compensator's
    reach (a contribution there is free to prune); 1 means it is orthogonal to
    V (irreplaceable, must keep).

    Args:
        V: ``(d, K)`` orthonormal basis from :func:`recoverable_subspace`.
        d: output dimension (required only when V has zero columns).

    Returns:
        ``(d,)`` tensor of unrecoverabilities. With an empty subspace every
        coordinate is fully unrecoverable (``U_j = 1``) and RAMP == Wanda.
    """
    if V.numel() == 0 or V.shape[1] == 0:
        if d is None:
            d = V.shape[0]
        return torch.ones(d, dtype=torch.float32, device=V.device)
    row_energy = (V.float() ** 2).sum(dim=1)        # ||V[j, :]||^2 in [0, 1]
    return (1.0 - row_energy).clamp(min=0.0).add(eps).sqrt()


def project_onto(V: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of rows of ``x`` (``(*, d)``) onto ``span(V)``."""
    if V.numel() == 0 or V.shape[1] == 0:
        return torch.zeros_like(x)
    coeff = x.float() @ V.float()        # (*, K)
    return coeff @ V.float().T           # (*, d)


def residual_after_subspace(dZ: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """``dZ`` with its ``span(V)`` component removed (the unrecoverable part)."""
    return dZ.float() - project_onto(V, dZ)


def principal_angle_cosine(a: torch.Tensor, V: torch.Tensor) -> float:
    """Cosine of the angle between vector ``a`` and subspace ``span(V)``.

    Used by the theory diagnostics: it measures how aligned Wanda's importance
    direction is with the compensator subspace (the quantity that bounds the
    sequential-vs-joint gap; see :mod:`ramp.theory`).
    """
    a = a.float().flatten()
    na = a.norm()
    if na <= 0 or V.numel() == 0 or V.shape[1] == 0:
        return 0.0
    proj = project_onto(V, a.unsqueeze(0)).squeeze(0)
    return float((proj.norm() / na).clamp(0.0, 1.0))
