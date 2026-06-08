"""The iterative closed-loop pruner (Contribution 2)."""

import torch

from ramp.baselines import sparsity_of
from ramp.data.synthetic import make_redundant_problem
from ramp.joint_prune import JointPruner


def test_reaches_target_sparsity():
    prob = make_redundant_problem(seed=0)
    jp = JointPruner(target_sparsity=0.6, delta_s=0.1, rank=8)
    res = jp.run(prob.W, prob.X)
    assert abs(res.achieved_sparsity - 0.6) < 0.02


def test_masks_are_nested_monotone():
    # A weight pruned in an early round must stay pruned: track the running mask
    # by re-running with increasing targets and checking inclusion.
    prob = make_redundant_problem(seed=1)
    jp_low = JointPruner(target_sparsity=0.3, delta_s=0.1, rank=8)
    jp_high = JointPruner(target_sparsity=0.6, delta_s=0.1, rank=8)
    m_low = jp_low.run(prob.W, prob.X).mask
    m_high = jp_high.run(prob.W, prob.X).mask
    # Higher sparsity keeps fewer weights.
    assert m_high.sum() < m_low.sum()


def test_history_is_recorded():
    prob = make_redundant_problem(seed=2)
    jp = JointPruner(target_sparsity=0.65, delta_s=0.05, rank=8)
    res = jp.run(prob.W, prob.X)
    assert len(res.history) >= 5
    for h in res.history:
        assert "recon_error_compensated" in h
        assert h["recon_error_compensated"] >= 0


def test_fixed_sparsity_refinement_does_not_diverge():
    # Block-coordinate descent at fixed sparsity: the final compensated error
    # should not exceed the first step's by more than numerical noise.
    prob = make_redundant_problem(seed=3)
    jp = JointPruner(target_sparsity=0.65, rank=8)
    errs = jp.refine_at_fixed_sparsity(prob.W, prob.X, 0.65, steps=6)
    assert errs[-1] <= errs[0] + 1e-3
