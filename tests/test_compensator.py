"""The RestoreLCC-style compensator."""

import torch

from ramp.compensator import Compensator


def test_free_bias_recovers_constant_loss_exactly():
    # If the activation loss is a pure constant across samples, a free-bias
    # constant compensator must drive the residual to ~0.
    N, d = 64, 8
    const = torch.arange(d).float()
    dZ = const.unsqueeze(0).repeat(N, 1)
    comp = Compensator(rank=4, include_bias=True).fit(dZ)
    assert comp.residual_norm(dZ) < 1e-4


def test_compensator_reduces_residual():
    torch.manual_seed(0)
    N, d = 128, 12
    dZ = 3.0 + torch.randn(N, d)          # nonzero mean + noise
    comp = Compensator(rank=6, include_bias=True).fit(dZ)
    assert comp.residual_norm(dZ) < dZ.norm()


def test_subspace_orthonormal():
    torch.manual_seed(2)
    dZ = torch.randn(50, 10)
    comp = Compensator(rank=4).fit(dZ)
    V = comp.subspace
    assert V.shape == (10, 4)
    assert torch.allclose(V.T @ V, torch.eye(4), atol=1e-5)


def test_zero_rank_no_bias_is_no_op():
    torch.manual_seed(3)
    dZ = torch.randn(20, 5)
    comp = Compensator(rank=0, include_bias=False).fit(dZ)
    assert torch.allclose(comp.c, torch.zeros(5))
    assert comp.residual_norm(dZ) == torch.linalg.norm(dZ.float()).item()


def test_per_coordinate_residual_shape():
    torch.manual_seed(4)
    dZ = torch.randn(30, 7)
    comp = Compensator(rank=3, include_bias=True).fit(dZ)
    pc = comp.per_coordinate_residual(dZ)
    assert pc.shape == (7,)
    assert (pc >= 0).all()
