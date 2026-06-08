"""Faithfulness of the RestoreLCC lost-component math (Eqs. 3-4)."""

import torch

from ramp.llm.restorelcc import _main_component_head, compute_main_components


def test_full_rank_main_component_equals_mean_loss():
    # c_h = Σ_i mean(U[:,i]) S_i V_i over ALL singular directions == mean_t(dZ).
    torch.manual_seed(0)
    dZ = torch.randn(64, 16)
    full = _main_component_head(dZ, rank=16)
    assert torch.allclose(full, dZ.mean(dim=0), atol=1e-5)


def test_truncation_reduces_to_subset_of_mean_energy():
    # Rank-1 truncation should have no more norm than the full mean component
    # (it keeps only the top direction's share).
    torch.manual_seed(1)
    dZ = torch.randn(128, 32)
    c1 = _main_component_head(dZ, rank=1)
    cfull = _main_component_head(dZ, rank=32)
    assert c1.norm() <= cfull.norm() + 1e-4


def test_constant_loss_recovered_at_rank_one():
    # If the loss is a pure constant across samples, it is rank-1 and a rank-1
    # main component recovers it exactly.
    const = torch.arange(8).float()
    dZ = const.unsqueeze(0).repeat(50, 1) + 0.0
    c = _main_component_head(dZ, rank=1)
    assert torch.allclose(c, const, atol=1e-4)


def test_compute_main_components_shapes():
    torch.manual_seed(2)
    H, D, N = 4, 8, 20
    dense = {0: torch.randn(N, H, D), 1: torch.randn(N, H, D)}
    pruned = {0: torch.randn(N, H, D), 1: torch.randn(N, H, D)}
    comps, energy = compute_main_components(dense, pruned, rank=3)
    assert comps[0].shape == (H, D)
    assert energy[0].shape == (H,)
    assert (energy[0] >= 0).all()
