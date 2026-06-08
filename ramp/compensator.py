"""The compensator: RestoreLCC-style lost-component injection.

RestoreLCC (Feng et al., NeurIPS 2025 Spotlight) restores a pruned model by
adding back, per attention head, a *constant* vector that re-injects the
information lost to pruning:

    dZ^(l,h) = Z_dense^(l,h) - Z_pruned^(l,h)            (Eq. 2, over N samples)
    dZ = U Sigma V^T                                     (Eq. 3, SVD)
    c_learned = sum_i beta_i v_i + b                     (Eq. 8)
    z~_p = z_p + c_learned                               (compensated head output)

The directions ``v_i`` (right singular vectors of dZ) are fixed; the scalar
magnitudes ``beta_i`` and bias ``b`` are learned. Because ``c_learned`` is the
same for every token, it is absorbed into the attention block's bias at
inference time — sparsity and speed are preserved.

RAMP uses this object in two ways:
  1. as the recovery mechanism applied after pruning (``apply``);
  2. as the source of the *recoverable subspace* ``V`` that the recoverability
     score is measured against (``subspace``).

For pure activation matching (the first term of RAMP's objective) the optimal
constant has a closed form — the per-coordinate mean of dZ, optionally confined
to ``span(V)`` — so we fit it directly rather than by SGD. ``refine_to`` is
provided for the task-loss term, where magnitudes are tuned by gradient descent
exactly as in RestoreLCC.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ramp.utils.linalg import project_onto, recoverable_subspace


@dataclass
class Compensator:
    """A per-region constant compensator ``c in R^d`` plus its subspace ``V``.

    Args:
        rank:           number of SVD directions K the compensator may express
                        (RestoreLCC's K). ``rank=0`` disables compensation.
        include_bias:   if True, a free bias absorbs the full mean of dZ (the
                        ``b`` term of Eq. 8); the constant may then leave
                        ``span(V)``. If False, the constant is confined to
                        ``span(V)`` (the bias is folded into the directions).
        center_subspace: passed through to the SVD — see
                        :func:`ramp.utils.linalg.recoverable_subspace`.
    """

    rank: int = 16
    include_bias: bool = False
    center_subspace: bool = False
    V: torch.Tensor = field(default=None, repr=False)
    s: torch.Tensor = field(default=None, repr=False)
    c: torch.Tensor = field(default=None, repr=False)

    def fit(self, dZ: torch.Tensor) -> "Compensator":
        """Fit ``c`` (and capture ``V``) from the activation loss ``dZ`` (N, d)."""
        dZ = dZ.float()
        self.V, self.s = recoverable_subspace(dZ, self.rank,
                                              center=self.center_subspace)
        mean = dZ.mean(dim=0)                          # best constant (LS) = mean
        if self.include_bias:
            self.c = mean
        else:
            self.c = project_onto(self.V, mean.unsqueeze(0)).squeeze(0)
        return self

    @property
    def subspace(self) -> torch.Tensor:
        """The orthonormal basis ``V`` (d, K) of the compensator's reach."""
        if self.V is None:
            raise RuntimeError("Compensator.fit must be called before use.")
        return self.V

    def apply(self, Z_pruned: torch.Tensor) -> torch.Tensor:
        """Return the compensated activation ``Z_pruned + c`` (broadcast)."""
        if self.c is None:
            raise RuntimeError("Compensator.fit must be called before apply.")
        return Z_pruned + self.c

    def residual(self, dZ: torch.Tensor) -> torch.Tensor:
        """``dZ - c`` (broadcast): what the compensator could *not* recover."""
        if self.c is None:
            raise RuntimeError("Compensator.fit must be called before use.")
        return dZ.float() - self.c

    def residual_norm(self, dZ: torch.Tensor) -> float:
        """Frobenius norm of the post-compensation residual."""
        return float(self.residual(dZ).norm())

    def per_coordinate_residual(self, dZ: torch.Tensor) -> torch.Tensor:
        """Per-output-coordinate RMS of the residual (drives the feedback loop).

        Step E of the RAMP loop protects coordinates the compensator struggles
        with; this is the signal it reads.
        """
        return self.residual(dZ).pow(2).mean(dim=0).sqrt()

    @torch.no_grad()
    def _refit_disabled(self):  # pragma: no cover - placeholder marker
        pass

    def refine_to(self, Z_pruned: torch.Tensor, target: torch.Tensor,
                  steps: int = 200, lr: float = 1e-2,
                  weight: torch.Tensor | None = None) -> "Compensator":
        """Optionally tune per-direction magnitudes by gradient descent.

        Implements RestoreLCC's learned-magnitude recovery for the *task-loss*
        term of RAMP's objective: with directions ``V`` fixed, learn
        ``beta in R^K`` (and a bias) so that ``Z_pruned + V beta (+ b)`` matches
        a (possibly reweighted) ``target``. For plain activation matching this
        returns the same answer as :meth:`fit`; it earns its keep when ``target``
        or ``weight`` encodes a downstream objective rather than raw dZ.
        """
        if self.V is None:
            raise RuntimeError("Compensator.fit must be called before refine.")
        V = self.V.float()
        K = V.shape[1]
        beta = torch.zeros(K, requires_grad=True)
        params = [beta]
        bias = None
        if self.include_bias:
            bias = torch.zeros(V.shape[0], requires_grad=True)
            params.append(bias)
        opt = torch.optim.Adam(params, lr=lr)
        Zp, tgt = Z_pruned.float(), target.float()
        w = None if weight is None else weight.float()
        for _ in range(steps):
            opt.zero_grad()
            c = V @ beta + (bias if bias is not None else 0.0)
            err = (Zp + c) - tgt
            loss = (err.pow(2) * w).mean() if w is not None else err.pow(2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.c = (V @ beta + (bias if bias is not None else 0.0)).detach()
        return self
