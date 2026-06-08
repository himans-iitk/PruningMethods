"""Contribution 2 — the iterative closed-loop joint pruner.

The model is gently squeezed to the target sparsity over several rounds. Each
round (following Part 7's pseudocode):

    A. Estimate the compensator subspace from the activation loss of a small
       Wanda *look-ahead probe* at the next sparsity level, and read off the
       per-coordinate recoverable fraction ``rho``.
    B. Score surviving weights by the recoverability score (Eq. RAMP-1) times a
       per-coordinate ``protect`` factor, and zero the extra fraction with the
       lowest score (nested: a pruned weight stays pruned).
    C. Re-fit the compensator on the new mask's activation loss.
    D. Measure the per-coordinate residual the compensator could NOT absorb.
    E. Feed it back: coordinates the compensator struggles with are *protected*
       next round; coordinates it absorbs cheaply may be pruned harder.

Step E is the closed loop no prune-then-restore pipeline has. Everything operates
on a single linear ``Z = X W^T``; the LLM driver calls this per attention-head
output projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ramp.baselines import global_mask, sparsity_of, wanda_score
from ramp.compensator import Compensator
from ramp.recoverability import (
    pruned_output,
    recoverability_score,
    recoverable_fraction,
)
from ramp.utils.logging_utils import get_logger

_log = get_logger("ramp.joint_prune")


@dataclass
class JointPruneResult:
    mask: torch.Tensor
    compensator: Compensator
    rho: torch.Tensor
    protect: torch.Tensor
    history: list = field(default_factory=list)

    @property
    def achieved_sparsity(self) -> float:
        return sparsity_of(self.mask)


class JointPruner:
    """Closed-loop recoverability-aware pruner for one linear layer."""

    def __init__(self, target_sparsity: float = 0.65, rank: int = 16,
                 delta_s: float = 0.05, free_bias: bool = True,
                 feedback_strength: float = 0.5,
                 protect_floor: float = 0.25, protect_ceil: float = 4.0):
        self.target_sparsity = float(target_sparsity)
        self.rank = int(rank)
        self.delta_s = float(delta_s)
        self.free_bias = bool(free_bias)
        self.feedback_strength = float(feedback_strength)
        self.protect_floor = float(protect_floor)
        self.protect_ceil = float(protect_ceil)

    # -- internals ---------------------------------------------------------- #
    def _rho(self, dZ: torch.Tensor, d_out: int) -> tuple[torch.Tensor, Compensator]:
        comp = Compensator(rank=self.rank, include_bias=self.free_bias).fit(dZ)
        rho = recoverable_fraction(comp.subspace, d_out, free_bias=self.free_bias)
        return rho, comp

    def _update_protect(self, protect: torch.Tensor,
                        per_coord_resid: torch.Tensor) -> torch.Tensor:
        """Step E: raise protection where the compensator left large residual."""
        r = per_coord_resid / (per_coord_resid.mean() + 1e-12)
        update = r.clamp(min=1e-3) ** self.feedback_strength
        protect = protect * update
        protect = protect / (protect.mean() + 1e-12)        # keep budget meaning
        return protect.clamp(self.protect_floor, self.protect_ceil)

    # -- public ------------------------------------------------------------- #
    def run(self, W: torch.Tensor, X: torch.Tensor) -> JointPruneResult:
        W = W.float()
        X = X.float()
        d_out, _ = W.shape
        Z_dense = X @ W.T
        wscore = wanda_score(W, X)

        mask = torch.ones_like(W, dtype=torch.bool)
        protect = torch.ones(d_out, device=W.device)
        rho = torch.zeros(d_out, device=W.device)
        comp = Compensator(rank=self.rank, include_bias=self.free_bias)
        comp.fit(Z_dense * 0.0)                              # trivial c = 0
        history = []

        current = 0.0
        max_rounds = int(self.target_sparsity / max(self.delta_s, 1e-3)) + 2
        for _ in range(max_rounds):
            if current >= self.target_sparsity - 1e-9:
                break
            nxt = min(current + self.delta_s, self.target_sparsity)

            # Step A: look-ahead probe -> recoverable fraction rho.
            probe = global_mask(wscore, nxt)
            dZ_probe = Z_dense - pruned_output(X, W, probe)
            rho, _ = self._rho(dZ_probe, d_out)

            # Step B: nested global prune by recoverability ⊙ protect.
            score = recoverability_score(W, X, rho) * protect.unsqueeze(1)
            score = score.masked_fill(~mask, float("-inf"))   # keep pruned pruned
            mask = global_mask(score, nxt)

            # Step C: re-fit the compensator on the chosen mask.
            dZ = Z_dense - pruned_output(X, W, mask)
            comp = Compensator(rank=self.rank,
                               include_bias=self.free_bias).fit(dZ)

            # Step D + E: residual feedback.
            protect = self._update_protect(
                protect, comp.per_coordinate_residual(dZ))

            current = sparsity_of(mask)
            history.append({
                "sparsity": round(current, 4),
                "recon_error": float(dZ.norm()),
                "recon_error_compensated": comp.residual_norm(dZ),
            })

        _log.info("JointPruner done: sparsity=%.4f rounds=%d final_comp_err=%.4g",
                  sparsity_of(mask), len(history),
                  history[-1]["recon_error_compensated"] if history else float("nan"))
        return JointPruneResult(mask=mask, compensator=comp, rho=rho,
                                protect=protect, history=history)

    def refine_at_fixed_sparsity(self, W: torch.Tensor, X: torch.Tensor,
                                 sparsity: float, steps: int = 8) -> list:
        """Block-coordinate descent at a fixed sparsity (convergence diagnostic).

        Alternates (mask-step | compensator-step) and records the compensated
        error each step — the empirical analogue of the monotone-descent claim.
        """
        W = W.float(); X = X.float()
        d_out = W.shape[0]
        Z_dense = X @ W.T
        protect = torch.ones(d_out, device=W.device)
        rho = torch.zeros(d_out, device=W.device)
        errs = []
        for _ in range(steps):
            score = recoverability_score(W, X, rho) * protect.unsqueeze(1)
            mask = global_mask(score, sparsity)
            dZ = Z_dense - pruned_output(X, W, mask)
            comp = Compensator(rank=self.rank,
                               include_bias=self.free_bias).fit(dZ)
            errs.append(comp.residual_norm(dZ))
            rho, _ = self._rho(dZ, d_out)
            protect = self._update_protect(
                protect, comp.per_coordinate_residual(dZ))
        return errs
