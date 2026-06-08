"""Calibration hooks for RAMP on real linears.

``WrappedRAMP`` extends Wanda's forward-only accumulator with the per-input-column
*mean* ``E[x_j]`` (Wanda already needs ``E[x_j^2]``). That is everything the
free-bias recoverability score requires:

    S_RAMP(W_ij) = |W_ij| * sqrt( E[x_j^2] - E[x_j]^2 )  =  |W_ij| * std(x_j)

i.e. Wanda with the input column's RMS replaced by its standard deviation. A
constant (DC) input direction has ``std = 0`` and so scores 0 — RAMP prunes the
weights reading it and lets the compensator restore their constant contribution.

For the rank-K subspace variant (``free_bias=False``) the per-output-coordinate
``rho`` is needed; that requires caching the activation loss ``dZ`` and is left
to :func:`ramp.llm.prune_llm.fit_output_compensators` (a second pass).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WrappedRAMP:
    """Accumulate ``E[x_j]`` and ``E[x_j^2]`` per input column of an ``nn.Linear``."""

    def __init__(self, layer: nn.Linear, device: torch.device,
                 sample_size: int = 0):
        self.layer = layer
        self.device = device
        d_in = layer.weight.shape[1]
        d_out = layer.weight.shape[0]
        self.mean_row = torch.zeros(d_in, device=device, dtype=torch.float32)
        self.sq_row = torch.zeros(d_in, device=device, dtype=torch.float32)
        self.out_mean = torch.zeros(d_out, device=device, dtype=torch.float32)
        self.nsamples = 0
        # Optional buffer of raw input rows for the iterative pruner (which needs
        # the actual activation-loss matrix, not just its moments). Stored in
        # fp16 on-device and capped at ``sample_size`` to bound memory.
        self.sample_size = int(sample_size)
        self._sample = [] if sample_size > 0 else None
        self._n_collected = 0

    def add_batch_forward(self, inp: torch.Tensor, out: torch.Tensor = None):
        if inp.dim() == 3:
            inp = inp.reshape(-1, inp.shape[-1])
        inp = inp.float()
        n_new = inp.shape[0]
        denom = self.nsamples + n_new
        self.mean_row *= self.nsamples / denom
        self.mean_row += inp.sum(dim=0) / denom
        self.sq_row *= self.nsamples / denom
        self.sq_row += inp.pow(2).sum(dim=0) / denom
        if out is not None:
            o = out.reshape(-1, out.shape[-1]).float()
            self.out_mean *= self.nsamples / denom
            self.out_mean += o.sum(dim=0) / denom
        if self._sample is not None and self._n_collected < self.sample_size:
            take = min(n_new, self.sample_size - self._n_collected)
            self._sample.append(inp[:take].half())
            self._n_collected += take
        self.nsamples += n_new

    def input_sample(self) -> torch.Tensor:
        """``(N_s, d_in)`` buffered input rows (fp16) for the iterative pruner."""
        if not self._sample:
            raise RuntimeError("no input sample collected (sample_size=0)")
        return torch.cat(self._sample, dim=0)

    def input_std(self) -> torch.Tensor:
        """``sqrt(E[x_j^2] - E[x_j]^2)`` per input column (>= 0)."""
        return (self.sq_row - self.mean_row.pow(2)).clamp(min=0.0).sqrt()

    def input_rms(self) -> torch.Tensor:
        """``sqrt(E[x_j^2])`` — Wanda's input scale (for the baseline)."""
        return self.sq_row.sqrt()

    def wanda_score(self) -> torch.Tensor:
        W = self.layer.weight.data.float()
        return W.abs() * self.input_rms().unsqueeze(0)

    def ramp_score(self) -> torch.Tensor:
        """Free-bias RAMP score ``|W| * std(x_j)``."""
        W = self.layer.weight.data.float()
        return W.abs() * self.input_std().unsqueeze(0)

    def free(self):
        self.mean_row = None
        self.sq_row = None
        self._sample = None
        # out_mean is kept: the compensator reads it after pruning.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
