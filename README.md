# RAMP — Recoverability-Aware Mask Pruning for LLMs

RAMP is a **compensator-coupled** pruner. Where Wanda asks *"which weight
contributes least?"*, RAMP asks *"which weight is most **redundant given a
recovery mechanism**?"* — and closes the loop so the compensator's residual
feeds back into the next pruning decision.

It builds directly on **RestoreLCC** (Feng et al., *Restoring Pruned LLMs via
Lost Component Compensation*, NeurIPS 2025 Spotlight, [arXiv:2510.21834](https://arxiv.org/abs/2510.21834)),
whose constant lost-component compensator is the recovery mechanism RAMP prunes
*against*.

## The core insight

> A weight's true importance is not how much it contributes to the output — it is
> how much of that contribution a compensator **cannot reconstruct** from the
> other surviving weights.

A RestoreLCC compensator adds a *constant* vector to a pruned module's output, so
it can only cancel the part of a lost contribution that is **constant across
samples** (its mean), and only along the rank-K subspace `V` it can express.
Pruning weight `W_ij` of a linear `Z = X Wᵀ` removes the contribution
`w_ij · x_j` from output coordinate `i`; its **unrecoverable** energy gives the

**Recoverability Score (Contribution 1):**

```
S_RAMP(W_ij) = |W_ij| · sqrt( E[x_j²] − ρ_i · E[x_j]² )₊
```

where `ρ_i = ‖P_V e_i‖² ∈ [0,1]` is the fraction of coordinate `i` the
compensator reaches (`ρ_i = 1` for a free bias). Read the limits:

| regime | score becomes | meaning |
|---|---|---|
| `ρ = 0` (no compensator) | `\|W\| √E[x²]` | **exactly Wanda** |
| column `j` zero-mean | `\|W\| √E[x²]` | varying contribution — never discounted |
| `ρ = 1` (free bias) | `\|W\| · std(x_j)` | only the **variance** is unrecoverable; a pure-DC weight scores **0** and is free to prune even when Wanda ranks it top |

So **RAMP is Wanda with the input column's RMS replaced by its standard
deviation.** Selection is *global* (rows compete) so `ρ_i` actually changes which
weights survive.

## The four contributions

1. **Recoverability Score** — `ramp/recoverability.py`. Couples the pruner's
   decision to the compensator's expressive power; strictly generalises Wanda.
2. **Iterative closed-loop pruner** — `ramp/joint_prune.py`. Gently squeezes to
   the target sparsity; each round fits the compensator, measures the
   per-coordinate residual, and **protects** the coordinates it could not absorb
   from further pruning (the closed loop no prune-then-restore pipeline has).
3. **Theory diagnostics** — `ramp/theory.py`. `L_joint ≤ L_seq` (sequential is a
   feasible point of the joint problem), the Wanda/compensator alignment that
   bounds the gap, and a fixed-sparsity coordinate-descent convergence curve.
4. **Experimental plan** — `ramp/llm/` + `scripts/`. RAMP vs Wanda/RestoreLCC at
   matched sparsity on LLaMA-2, WikiText-2 PPL + commonsense reasoning.

## What runs where

| Layer | Files | Compute |
|---|---|---|
| Core algorithm (score, compensator, joint loop, theory) | `ramp/{recoverability,compensator,joint_prune,theory,baselines}.py` | **CPU** |
| Synthetic proof that RAMP beats Wanda | `experiments/synthetic_proof.py`, `ramp/data/synthetic.py` | **CPU** |
| Unit tests (31) | `tests/` | **CPU** |
| LLM integration (HF causal LMs) | `ramp/llm/`, `ramp/eval/`, `ramp/data/calibration.py` | **GPU / SLURM** |

## Quick start (CPU — no GPU needed)

```bash
module load StdEnv/2023 python/3.11 arrow/21.0.0
source /project/def-mageed/himishra/venv/bin/activate
export PYTHONPATH="$PWD:$PYTHONPATH"

pytest tests/ -q                       # 31 tests, ~8s
python -m experiments.synthetic_proof --sparsity 0.65 --rank 8
bash scripts/run_synthetic.sh          # multi-seed + sparsity sweep -> CSV
```

The synthetic proof builds a dense layer where some output coordinates carry
large but **recoverable** (constant/DC) weights that Wanda over-values. Typical
output at 65% sparsity:

```
method             sparsity     recon  recon+comp     task  keep_dc keep_vary
wanda                0.6501  60.5815    60.50552  2.54146      1.0     0.322
ramp_single_shot     0.6501 1071.875    53.28913  2.68034      0.0     0.365
ramp_iterative       0.6501 1071.846    53.84593  2.60127      0.0     0.365

[theory] seq_vs_joint: L_seq=60.51  L_joint=53.29  gap=7.22  joint_no_worse=True
```

RAMP makes "bad-looking" raw pruning decisions (huge uncompensated error) that
the compensator cleans up to a **lower final error than Wanda** — keeping 0% of
the recoverable DC weights and reallocating that budget to varying weights.

## LLM path — the three-way comparison (GPU / SLURM)

Pruning has two orthogonal axes, so the comparison is clean:

- **mask**: `wanda` (`|W|·rms`) · `ramp` (single-shot `|W|·std`) ·
  `ramp_iterative` (full closed-loop joint prune↔compensate↔feedback) · `magnitude`
- **compensator**: `none` · `restorelcc` (per-head rank-k lost component) · `constant`

The comparison configs (all C4 calibration, all evaluated on WikiText-2 PPL +
the RestoreLCC commonsense suite — directly comparable):

| # | config | `--mask` | `--compensator` |
|---|---|---|---|
| 1 | Wanda | `wanda` | `none` |
| 2 | Wanda + RestoreLCC | `wanda` | `restorelcc` |
| 3 | **RAMP** (single-shot mask) + RestoreLCC | `ramp` | `restorelcc` |
| 4 | **RAMP** (iterative closed loop) + RestoreLCC | `ramp_iterative` | `restorelcc` |

Config 3/4 vs 2 isolates the contribution of RAMP's mask under the *same* recovery
mechanism — the paper's target claim ("RAMP @ 50% beats Wanda+RestoreLCC @ 50%").
`ramp` is the deployable single-shot score; `ramp_iterative` runs the full Part-7
algorithm per linear (gentle squeeze over rounds, recompute recoverability each
round, re-protect coordinates the compensator could not absorb) — it needs the
buffered input sample (`--sample_size`, default 512) and is slower.

```bash
sbatch scripts/smoke_test.sh                       # tiny llama, all 3 configs, ~5 min
sbatch scripts/run_comparison.sh huggyllama/llama-7b 0.5   # the full 3-way table
# or one config at a time:
sbatch scripts/run_main.sh wanda none       0.5
sbatch scripts/run_main.sh wanda restorelcc 0.5
sbatch scripts/run_main.sh ramp  restorelcc 0.5
```

**Reproduce the Wanda baseline before trusting any delta** (WikiText-2 PPL).

### RestoreLCC fidelity

`ramp/llm/restorelcc.py` is reimplemented from the authors' repo
([zijian678/restorelcc](https://github.com/zijian678/restorelcc)):

- **Faithful** — the per-head lost-component extraction `utils/components.py`
  (Eqs. 2–4): cache dense vs pruned head outputs (`o_proj` input, `H×D`),
  `dZ = Z_dense − Z_pruned`, SVD, `c_h = Σ_{i<k} mean(U[:,i])·S_i·V_i` (rank-k,
  k=10). Injected as `o_proj.bias += W_o·c_full` — the constant of their
  `modeling_llama`, free at inference (unit-tested: rank-full `c_h` = `mean(dZ)`).
- **Deviation** — head selection here ranks by calibration lost-energy
  (`--topk_heads`), not the paper's contrastive-probing accuracy; and magnitudes
  use the closed-form mean coefficient rather than gradient-trained on Alpaca.
  These need task-labeled data the C4-only comparison does not use. To reproduce
  the authors' *full* trained method (probing + learned magnitudes), run their
  repo on a Wanda-pruned checkpoint — see `scripts/restorelcc_full/README.md`.

## Status / honest TODO

- Core + synthetic + theory + unit tests (32): **done, validated on CPU**.
- LLM pipeline — Wanda / Wanda+RestoreLCC / RAMP masks + per-head RestoreLCC
  compensator: **implemented and shape-validated end-to-end on a fake LLaMA**;
  run `scripts/smoke_test.sh` on a GPU, then `scripts/run_comparison.sh`.
- Authors' *trained* RestoreLCC (Alpaca magnitudes + contrastive head selection):
  bridge documented in `scripts/restorelcc_full/`, not vendored.
- FLAP / SparseGPT compensator baselines: not yet ported.

## Layout

| Path | Purpose |
|---|---|
| `ramp/recoverability.py` | Contribution 1 — the recoverability score |
| `ramp/compensator.py` | RestoreLCC lost-component compensator + subspace |
| `ramp/joint_prune.py` | Contribution 2 — iterative closed-loop pruner |
| `ramp/theory.py` | Contribution 3 — seq-vs-joint, alignment, convergence |
| `ramp/baselines.py` | Wanda / magnitude scores + global/per-row selection |
| `ramp/utils/linalg.py` | subspace projection / unrecoverability primitives |
| `ramp/data/synthetic.py` | the redundancy problem RAMP provably wins |
| `ramp/llm/prune_llm.py` | driver: calibrate → mask → compensate |
| `ramp/llm/restorelcc.py` | faithful RestoreLCC per-head lost-component compensation |
| `ramp/llm/run_ramp.py` | CLI (`--mask` × `--compensator`) + WikiText-2 / zero-shot |
| `experiments/synthetic_proof.py` | the headline CPU experiment |
| `scripts/run_comparison.sh` | the 3-way LLaMA-7B comparison |
| `tests/` | 32 offline unit tests |

## References

- RestoreLCC — Feng et al., NeurIPS 2025 ([arXiv:2510.21834](https://arxiv.org/abs/2510.21834), [code](https://github.com/zijian678/restorelcc))
- Wanda — Sun et al., ICLR 2024 (https://github.com/locuslab/wanda)
- SparseGPT — Frantar & Alistarh, ICML 2023
- Sibling project: `~/FWanda` (Fisher-reweighted Wanda) — shares conventions.
