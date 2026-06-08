"""The recoverability score (Contribution 1) and its limits."""

import torch

from ramp.baselines import wanda_score
from ramp.recoverability import (
    recoverability_score,
    recoverable_fraction,
)


def test_reduces_to_wanda_when_rho_zero():
    torch.manual_seed(0)
    W = torch.randn(8, 16)
    X = torch.randn(64, 16)
    rho = torch.zeros(8)
    s_ramp = recoverability_score(W, X, rho)
    s_wanda = wanda_score(W, X)
    assert torch.allclose(s_ramp, s_wanda, atol=1e-5)


def test_dc_weight_scored_zero_with_free_bias():
    # Column 0 is a constant DC feature; with rho=1 its variance is 0, so any
    # weight on it scores 0 regardless of magnitude — the key RAMP behaviour.
    N, d_in, d_out = 100, 5, 4
    X = torch.randn(N, d_in)
    X[:, 0] = 1.0
    W = torch.zeros(d_out, d_in)
    W[0, 0] = 100.0                       # huge DC weight (Wanda would keep it)
    W[1, 1] = 1.0                         # ordinary varying weight
    rho = torch.ones(d_out)               # free-bias compensator
    s = recoverability_score(W, X, rho)
    assert s[0, 0] < 1e-4                 # DC weight -> recoverable -> ~0
    assert s[1, 1] > 0.1                  # varying weight retains importance


def test_varying_weight_never_discounted_even_if_recoverable_coord():
    # A zero-mean feature has E[x]=0, so the rho term cannot reduce its score:
    # a varying contribution is never falsely marked recoverable.
    N, d_in, d_out = 200, 4, 3
    X = torch.randn(N, d_in)              # all zero-mean
    W = torch.zeros(d_out, d_in)
    W[0, 1] = 2.0
    s_full = recoverability_score(W, X, torch.ones(d_out))
    s_none = recoverability_score(W, X, torch.zeros(d_out))
    assert torch.allclose(s_full[0, 1], s_none[0, 1], rtol=0.05)


def test_recoverable_fraction_free_bias_is_one():
    V = torch.zeros(6, 2)
    rho = recoverable_fraction(V, 6, free_bias=True)
    assert torch.allclose(rho, torch.ones(6))


def test_recoverable_fraction_from_subspace():
    d = 5
    V = torch.zeros(d, 1)
    V[0, 0] = 1.0
    rho = recoverable_fraction(V, d, free_bias=False)
    assert rho[0] > 0.99
    assert rho[1:].abs().max() < 1e-5
