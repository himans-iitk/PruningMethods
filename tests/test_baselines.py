"""Baseline scores and mask-selection rules."""

import torch

from ramp.baselines import (
    global_mask,
    magnitude_score,
    per_row_mask,
    sparsity_of,
    wanda_score,
)


def test_global_mask_hits_target_sparsity():
    torch.manual_seed(0)
    score = torch.rand(16, 32)
    for s in (0.0, 0.25, 0.5, 0.9):
        m = global_mask(score, s)
        assert abs(sparsity_of(m) - s) < 0.01


def test_per_row_mask_uniform_budget():
    torch.manual_seed(0)
    score = torch.rand(8, 40)
    m = per_row_mask(score, 0.5)
    # Every row keeps exactly half.
    assert torch.all(m.sum(dim=1) == 20)


def test_global_mask_keeps_highest_scores():
    score = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    m = global_mask(score, 0.5)             # keep top 2
    assert m.tolist() == [[False, False, True, True]]


def test_wanda_score_matches_formula():
    torch.manual_seed(0)
    W = torch.randn(4, 6)
    X = torch.randn(100, 6)
    expected = W.abs() * X.pow(2).mean(0).sqrt().unsqueeze(0)
    assert torch.allclose(wanda_score(W, X), expected, atol=1e-5)


def test_magnitude_score_is_abs():
    W = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    assert torch.allclose(magnitude_score(W), W.abs())
