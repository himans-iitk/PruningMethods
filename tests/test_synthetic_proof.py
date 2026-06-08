"""The headline claim: RAMP beats Wanda once a compensator is in the loop."""

import torch

from ramp.baselines import global_mask, sparsity_of, wanda_score
from ramp.compensator import Compensator
from ramp.data.synthetic import make_redundant_problem
from ramp.recoverability import pruned_output, ramp_single_shot
from ramp.theory import sequential_vs_joint


def _compensated_error(prob, mask, rank=8):
    X, W = prob.X.float(), prob.W.float()
    dZ = prob.dense_output() - pruned_output(X, W, mask)
    return Compensator(rank=rank, include_bias=True).fit(dZ).residual_norm(dZ)


def test_ramp_beats_wanda_compensated_recon():
    for seed in range(5):
        prob = make_redundant_problem(seed=seed)
        X, W = prob.X.float(), prob.W.float()
        wanda_mask = global_mask(wanda_score(W, X), 0.65)
        ramp_mask = ramp_single_shot(W, X, 0.65, rank=8, free_bias=True)["mask"]
        L_wanda = _compensated_error(prob, wanda_mask)
        L_ramp = _compensated_error(prob, ramp_mask)
        assert L_ramp < L_wanda, f"seed {seed}: RAMP {L_ramp} !< Wanda {L_wanda}"


def test_ramp_prunes_recoverable_dc_weights():
    prob = make_redundant_problem(seed=0)
    X, W = prob.X.float(), prob.W.float()
    ramp_mask = ramp_single_shot(W, X, 0.65, rank=8, free_bias=True)["mask"]
    dc = prob.dc_mask()
    kept_dc = (ramp_mask & dc).sum() / dc.sum()
    assert kept_dc < 0.05            # RAMP discards (almost) all DC weights
    wanda_mask = global_mask(wanda_score(W, X), 0.65)
    assert (wanda_mask & dc).sum() / dc.sum() > 0.9   # Wanda keeps them


def test_sequential_at_least_as_hard_as_joint():
    prob = make_redundant_problem(seed=0)
    out = sequential_vs_joint(prob.W, prob.X, 0.65, rank=8, free_bias=True)
    assert out["joint_no_worse"]
    assert out["gap"] >= -1e-6


def test_masks_hit_target_sparsity():
    prob = make_redundant_problem(seed=0)
    X, W = prob.X.float(), prob.W.float()
    ramp_mask = ramp_single_shot(W, X, 0.65, rank=8)["mask"]
    assert abs(sparsity_of(ramp_mask) - 0.65) < 0.01
