# CLAUDE.md — working notes for the RAMP project

## What this is
RAMP (Recoverability-Aware Mask Pruning): a compensator-coupled LLM pruner that
generalises Wanda by scoring weights by how much of their contribution a
RestoreLCC constant compensator *cannot* recover. Builds on RestoreLCC
(arXiv:2510.21834). Sibling repo `~/FWanda` shares all conventions.

## Environment (Compute Canada / SLURM)
Login node has no torch. To run anything:
```bash
module load StdEnv/2023 python/3.11 arrow/21.0.0
source /project/def-mageed/himishra/venv/bin/activate
export PYTHONPATH="$PWD:$PYTHONPATH"
```
The CPU core (score, compensator, joint loop, synthetic, tests) runs on the
login node. LLM work goes through SLURM (`scripts/*.sh`, source `scripts/_env.sh`).

## Key facts to keep straight
- Linear convention: `Z = X Wᵀ`, `W` is `(d_out, d_in)`; row `i` = output coord.
- Score: `S_RAMP = |W_ij| √(E[x_j²] − ρ_i E[x_j]²)`. `ρ=0` ⇒ Wanda; free bias
  ⇒ `ρ=1` ⇒ `|W| std(x_j)`. **Must use global selection** or `ρ_i` (per-row
  constant) cannot reorder within a row — same degeneracy F-Wanda hit.
- The compensator is **constant** (absorbs only the per-coordinate mean), so a
  varying (zero-mean) contribution is never discounted — the score is robust to
  a `V` polluted by varying directions.
- Synthetic win mechanism: recoverable rows carry large weights on `n_dc_feats`
  constant features; Wanda keeps them, RAMP prunes them all and reallocates.

## Commands
```bash
pytest tests/ -q                                   # 31 tests
python -m experiments.synthetic_proof --sparsity 0.65 --rank 8
sbatch scripts/smoke_test.sh                       # tiny LLM end-to-end
sbatch scripts/run_main.sh ramp 0.5                # real run
```

## Open TODO (GPU)
- Validate `scripts/smoke_test.sh` on a real GPU (free-bias compensator path).
- Rank-K subspace compensator + per-attention-head variant on LLMs: hook points
  in `ramp/llm/prune_llm.py`; needs the dense head-output cache wired.
- Port RestoreLCC + FLAP baselines for the headline table.
- Reproduce Wanda baseline (LLaMA-2-7B @ 50% → WikiText-2 PPL ≈ 6.92) first.
