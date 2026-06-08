"""Synthetic proof: RAMP beats Wanda once a compensator is in the loop.

Runs entirely on CPU in a second. For each method we (1) build a mask, (2) fit
the *same* RestoreLCC constant compensator on the mask's activation loss, and
(3) report the compensated reconstruction error and the downstream task error.
The headline assertion is that RAMP's compensated error is strictly below
Wanda's at the same sparsity — a decision Wanda provably cannot make, because
it is blind to recoverability.

Usage:
    python -m experiments.synthetic_proof --sparsity 0.65 --rank 8
    python -m experiments.synthetic_proof --seeds 5 --results_csv results/tables/synthetic.csv
"""

from __future__ import annotations

import argparse

import torch

from ramp.baselines import global_mask, magnitude_score, sparsity_of, wanda_score
from ramp.compensator import Compensator
from ramp.data.synthetic import make_redundant_problem
from ramp.joint_prune import JointPruner
from ramp.recoverability import pruned_output, ramp_single_shot
from ramp.theory import (
    recoverability_alignment,
    sequential_vs_joint,
)
from ramp.utils.logging_utils import append_result, get_logger

_log = get_logger("ramp.synthetic")


def _evaluate(prob, mask, rank: int, free_bias: bool) -> dict:
    """Fit a compensator on ``mask``'s loss and score reconstruction + task."""
    X, W = prob.X.float(), prob.W.float()
    Z_dense = prob.dense_output()
    Z_pruned = pruned_output(X, W, mask)
    dZ = Z_dense - Z_pruned
    comp = Compensator(rank=rank, include_bias=free_bias).fit(dZ)
    Z_comp = comp.apply(Z_pruned)

    readout = prob.readout.float()
    t_dense = Z_dense @ readout
    t_comp = Z_comp @ readout

    # Fraction of the large recoverable DC weights kept (RAMP should keep few:
    # they are free to delete) vs the budget that buys real varying weights.
    dc = prob.dc_mask()
    kept_dc = (mask & dc).sum().float() / dc.sum().clamp(min=1)
    vary_mask = ~dc
    kept_vary = (mask & vary_mask).sum().float() / vary_mask.sum().clamp(min=1)

    return {
        "achieved_sparsity": round(sparsity_of(mask), 4),
        "recon_error": round(float(dZ.norm()), 5),
        "recon_error_compensated": round(comp.residual_norm(dZ), 5),
        "task_error": round(float((t_dense - t_comp).pow(2).mean().sqrt()), 5),
        "kept_dc_frac": round(float(kept_dc), 3),
        "kept_vary_frac": round(float(kept_vary), 3),
    }


def run_once(sparsity: float, rank: int, free_bias: bool, seed: int) -> dict:
    prob = make_redundant_problem(seed=seed)
    X, W = prob.X.float(), prob.W.float()

    methods = {}

    # Baselines.
    methods["magnitude"] = global_mask(magnitude_score(W), sparsity)
    methods["wanda"] = global_mask(wanda_score(W, X), sparsity)

    # RAMP — single-shot and the iterative closed loop.
    methods["ramp_single_shot"] = ramp_single_shot(
        W, X, sparsity, rank=rank, free_bias=free_bias)["mask"]
    jp = JointPruner(target_sparsity=sparsity, rank=rank, delta_s=0.05,
                     free_bias=free_bias)
    methods["ramp_iterative"] = jp.run(W, X).mask

    rows = {name: _evaluate(prob, mask, rank, free_bias)
            for name, mask in methods.items()}

    diag = {
        "seq_vs_joint": sequential_vs_joint(W, X, sparsity, rank=rank,
                                            free_bias=free_bias),
        "alignment": round(recoverability_alignment(
            W, X, sparsity, rank=rank, include_bias=free_bias), 4),
    }
    return {"rows": rows, "diag": diag, "seed": seed}


def _print_table(out: dict, sparsity: float):
    rows = out["rows"]
    hdr = (f"{'method':<18}{'sparsity':>9}{'recon':>10}{'recon+comp':>12}"
           f"{'task':>9}{'keep_dc':>9}{'keep_vary':>10}")
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<18}{r['achieved_sparsity']:>9}{r['recon_error']:>10}"
              f"{r['recon_error_compensated']:>12}{r['task_error']:>9}"
              f"{r['kept_dc_frac']:>9}{r['kept_vary_frac']:>10}")
    d = out["diag"]
    print(f"\n[theory] seq_vs_joint @ s={sparsity}: "
          f"L_seq={d['seq_vs_joint']['L_seq']:.4f}  "
          f"L_joint={d['seq_vs_joint']['L_joint']:.4f}  "
          f"gap={d['seq_vs_joint']['gap']:.4f}  "
          f"joint_no_worse={d['seq_vs_joint']['joint_no_worse']}")
    print(f"[theory] wanda/compensator alignment cos = {d['alignment']}")


def main(args):
    torch.manual_seed(args.seed)
    wins = 0
    for s in range(args.seeds):
        seed = args.seed + s
        out = run_once(args.sparsity, args.rank, not args.no_free_bias, seed)
        if args.seeds == 1 or args.verbose:
            print(f"\n===== seed {seed} | sparsity {args.sparsity} =====")
            _print_table(out, args.sparsity)

        wanda = out["rows"]["wanda"]["recon_error_compensated"]
        ramp = min(out["rows"][m]["recon_error_compensated"]
                   for m in ("ramp_single_shot", "ramp_iterative"))
        if ramp < wanda:
            wins += 1

        if args.results_csv:
            for name, r in out["rows"].items():
                append_result({"experiment": "synthetic", "method": name,
                               "sparsity": args.sparsity,
                               "compensator_rank": args.rank, "seed": seed,
                               **r}, args.results_csv)

    print(f"\nRAMP beat Wanda (compensated recon error) on {wins}/{args.seeds} seeds.")
    if wins < args.seeds:
        _log.warning("RAMP did not win on every seed; inspect the parameters.")
    return wins == args.seeds


def cli():
    p = argparse.ArgumentParser(prog="ramp.synthetic_proof")
    p.add_argument("--sparsity", type=float, default=0.65)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--no_free_bias", action="store_true",
                   help="confine the compensator to its rank-K subspace instead "
                        "of giving it a free bias (rho from V, not 1).")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--results_csv", type=str, default=None)
    args = p.parse_args()
    ok = main(args)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    cli()
