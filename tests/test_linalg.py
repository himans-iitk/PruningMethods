"""Subspace / projection primitives."""

import torch

from ramp.utils.linalg import (
    coordinate_unrecoverability,
    principal_angle_cosine,
    project_onto,
    recoverable_subspace,
    residual_after_subspace,
)


def test_empty_subspace_is_fully_unrecoverable():
    V = torch.zeros(5, 0)
    U = coordinate_unrecoverability(V, d=5)
    assert torch.allclose(U, torch.ones(5))


def test_axis_aligned_subspace_zeroes_those_coordinates():
    # V spans e_0 and e_1 -> coords 0,1 fully recoverable, others fully not.
    d = 6
    V = torch.zeros(d, 2)
    V[0, 0] = 1.0
    V[1, 1] = 1.0
    U = coordinate_unrecoverability(V, d=d)
    assert U[0] < 1e-5 and U[1] < 1e-5
    assert torch.allclose(U[2:], torch.ones(d - 2), atol=1e-5)


def test_subspace_is_orthonormal_and_captures_energy():
    torch.manual_seed(0)
    # dZ with energy only in coordinates {0,1}: the rank-2 subspace must lie there.
    dZ = torch.zeros(50, 6)
    dZ[:, 0] = torch.randn(50)
    dZ[:, 1] = torch.randn(50)
    V, s = recoverable_subspace(dZ, rank=2)
    assert V.shape == (6, 2)
    # Columns orthonormal.
    assert torch.allclose(V.T @ V, torch.eye(2), atol=1e-5)
    # The residual outside the subspace is ~0 (all energy captured).
    assert residual_after_subspace(dZ, V).norm() < 1e-4


def test_projection_idempotent():
    torch.manual_seed(1)
    dZ = torch.randn(40, 8)
    V, _ = recoverable_subspace(dZ, rank=3)
    x = torch.randn(5, 8)
    p1 = project_onto(V, x)
    p2 = project_onto(V, p1)
    assert torch.allclose(p1, p2, atol=1e-5)


def test_principal_angle_bounds():
    V = torch.zeros(4, 1)
    V[0, 0] = 1.0
    assert principal_angle_cosine(torch.tensor([1.0, 0, 0, 0]), V) > 0.99
    assert principal_angle_cosine(torch.tensor([0.0, 1, 0, 0]), V) < 1e-5
