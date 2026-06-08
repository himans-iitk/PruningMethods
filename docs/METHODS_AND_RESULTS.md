# Pruning + Recovery Methods, and Results — Full Documentation

This document explains, at the transformer level, every pruning method (mask) and
recovery method (compensator) used in this project — **SparseGPT, Wanda, RAMP,
RestoreLCC, LoRA/DoRA** — with pointers to the exact code, the reasoning behind
each, and a complete account of the empirical results we obtained.

---

## 0. Transformer anatomy — what is pruned vs compensated

We use **LLaMA-2-7B**: `L = 32` decoder blocks, hidden `d = 4096`,
`H = 32` attention heads, head dim `d_h = d/H = 128`, MLP intermediate
`d_ff = 11008`. Every decoder block contains **7 linear weight matrices**
(PyTorch `nn.Linear`, convention `y = x Wᵀ`, so `W ∈ ℝ^{d_out × d_in}`; **row i =
output coordinate, column j = input feature**):

| module | matrix | shape (d_out × d_in) | role |
|---|---|---|---|
| attention | `q_proj`, `k_proj`, `v_proj` | 4096 × 4096 | build Q, K, V |
| attention | `o_proj` | 4096 × 4096 | mix head outputs back to residual |
| MLP | `gate_proj`, `up_proj` | 11008 × 4096 | expand |
| MLP | `down_proj` | 4096 × 11008 | contract |

* **Pruning (Wanda / SparseGPT / RAMP)** zeroes **individual scalar weights**
  inside *all seven* matrices — this is **unstructured** pruning. It does **not**
  delete whole heads or neurons; the tensors keep their shape, they just become
  sparse. "50% sparsity" = half of every matrix's entries are 0.
  Code that enumerates the targets: `ramp/llm/prune_llm.py::_all_linears` →
  `ramp/llm/model_loader.py::find_layers` (recursively finds every `nn.Linear`).

* **Recovery (RestoreLCC / LoRA / DoRA / constant)** does **not** un-prune
  weights. It adds something *on top* of the frozen pruned model:
  - **RestoreLCC**: a per-**attention-head** constant added to the head output
    (the input to `o_proj`), folded into `o_proj.bias` → free at inference.
  - **LoRA/DoRA**: trainable low-rank adapters `BA` added to each linear.
  - **constant**: a per-coordinate mean-shift bias on every linear (RAMP's
    simplest compensator).

The two axes are **independent** and combine as `(mask) + (recovery)`; the driver
`ramp/llm/run_ramp.py` exposes them as `--mask` × `--compensator`, and
`ramp/llm/prune_llm.py::prune` orchestrates *calibrate → mask → recover*.

---

## 1. Wanda  (mask)

> Sun et al., *A Simple and Effective Pruning Approach for LLMs*, ICLR 2024.
> Code: `ramp/llm/hooks.py::WrappedRAMP.wanda_score`, `ramp/baselines.py`.

**What it prunes.** Individual weights in all 7 matrices, **per output row**
(per-row top-k).

**Pipeline.**
1. Run one forward pass over the calibration set (128 C4 sequences × 2048
   tokens). A forward hook on each linear accumulates the per-input-column
   second moment `E[x_j²]` (`WrappedRAMP.add_batch_forward`, the `sq_row` buffer).
2. Score every weight:
   ```
   S_ij = |W_ij| · sqrt(E[x_j²]) = |W_ij| · ‖X_:,j‖₂ / √N
   ```
   (`WrappedRAMP.wanda_score`). Importance = weight magnitude × typical size of
   the input it multiplies.
3. **Per-row selection** (`baselines.py::per_row_mask`): within each output row
   `i`, keep the top `(1−s)` fraction of columns by `S_ij`, zero the rest. Every
   output neuron keeps the *same number* of incoming weights.
4. No weight update — just multiply `W` by the 0/1 mask.

**Reasoning.** A weight is unimportant if it is small **or** it multiplies an
input feature that is usually near zero. Wanda's insight over magnitude pruning
is the activation term `‖X_:,j‖`: in LLMs a few input channels have huge
activations ("massive activations"), so a small weight on a large-activation
channel still matters. Per-row selection (rather than global) keeps every output
neuron alive and is what makes Wanda strong (see "the tax" in §3).

---

## 2. SparseGPT  (mask)

> Frantar & Alistarh, *SparseGPT*, ICML 2023.
> Code: `ramp/llm/sparsegpt.py` (faithful port of `IST-DASLab/sparsegpt`).

**What it prunes.** Same targets as Wanda (all 7 matrices, unstructured), but it
**also updates the surviving weights** to compensate for the pruning error —
so it is pruning *plus* local reconstruction.

**Pipeline (per decoder block, in order).**
1. `capture_block_inputs`: stash the residual stream entering block 0 for every
   calibration sample (a `_Catcher` aborts after block 0). Blocks are then
   processed **sequentially**, feeding each block's *pruned* output to the next
   (`_run_block_forward`), so later blocks calibrate on already-pruned inputs.
2. For each linear in the block, accumulate the **input Hessian**
   `H = Σ_t x_t x_tᵀ ∈ ℝ^{d_in × d_in}` (`SparseGPT.add_batch`).
3. `SparseGPT.fasterprune` runs the **Optimal Brain Surgeon (OBS)** column sweep:
   - Compute `H⁻¹` via Cholesky (with `percdamp` dampening on the diagonal).
   - Walk columns left→right in blocks of 128. The pruning saliency of weight
     `W_ij` is `W_ij² / [H⁻¹]_jj²` (the OBS "cost of removing this weight").
   - Zero the lowest-saliency weights, and **propagate the introduced error to
     the not-yet-visited columns** via the inverse-Hessian update
     `W[:, j:] -= (err / [H⁻¹]_jj) · H⁻¹[j, j:]`. This is the weight
     reconstruction Wanda lacks.

**Reasoning.** OBS asks "if I delete this weight, how do I adjust the *remaining*
weights to best preserve the layer's output?" Using the second-order (Hessian)
information, SparseGPT both selects *and repairs*, which is why it is a stronger
mask than Wanda (confirmed in our results, §7).

---

## 3. RAMP — Recoverability-Aware Mask Pruning  (ours, mask)

> Code: `ramp/recoverability.py`, `ramp/llm/hooks.py::WrappedRAMP.ramp_score`,
> `ramp/joint_prune.py` (iterative variant), `ramp/data/synthetic.py` (proof).

**Core idea.** Wanda asks *"which weight contributes least?"* RAMP asks *"which
weight is most **redundant given a recovery mechanism**?"* A weight's true cost is
not how much it contributes, but **how much of its contribution a compensator
cannot rebuild from the surviving weights.**

**The score (the derivation).** Pruning weight `W_ij` removes the rank-1
contribution `w_ij · X_:,j` from output coordinate `i`. A RestoreLCC-style
*constant* compensator can put back any signal that is **constant across
samples** (its mean) along a subspace `V`. The *unrecoverable* energy of that
contribution is its **variance**, giving

```
S_RAMP(W_ij) = |W_ij| · sqrt( E[x_j²] − ρ_i · E[x_j]² )₊            (Eq. RAMP-1)
```

where `ρ_i = ‖P_V e_i‖² ∈ [0,1]` is how much of coordinate `i` the compensator
reaches. Read the limits:
- `ρ = 0` (no compensator) → `|W|·√E[x²]` = **exactly Wanda**.
- `ρ = 1` (free-bias compensator) → `|W|·std(x_j)`: only the **variance** is
  unrecoverable. A constant/DC input channel (`std ≈ 0`) scores **0** — RAMP
  prunes it because the compensator rebuilds its constant contribution for free.

So **RAMP is Wanda with the input column's RMS replaced by its standard
deviation.** Implemented in `WrappedRAMP.ramp_score` (needs `E[x_j]` *and*
`E[x_j²]`, i.e. one extra running mean over Wanda) and
`recoverability.recoverability_score`.

**What it prunes.** Same 7 matrices, unstructured. Two selection modes:
- `ramp_per_row`: per-row top-k (no tax — see §5). The `std`-vs-`rms` term varies
  per **input column**, so it reorders weights *within* a row even under per-row
  selection.
- `ramp_global`: matrix-wide top-k, needed only for the per-**row** `ρ_i` term to
  move budget across rows (pays the global-selection tax).

**Iterative ("closed-loop") variant** (`ramp/joint_prune.py::JointPruner`):
prune a little → fit the compensator → measure the per-coordinate residual it
could **not** absorb → *protect* those coordinates next round → repeat. This is
the "circular" pruner; the loop's compensator only *guides* the mask, the final
recovery is done by the chosen compensator.

**Reasoning / when it should help.** RAMP only changes decisions when (a) some
input channels are near-constant (DC) so their contribution is recoverable, and
(b) the budget is tight enough that *which* weights you keep matters. Our results
show this is exactly the high-sparsity regime — and also that the advantage
**washes out once the recovery is strong** (§7).

---

## 4. RestoreLCC — Lost Component Compensation  (recovery)

> Feng et al., *Restoring Pruned LLMs via Lost Component Compensation*,
> NeurIPS 2025 Spotlight (arXiv:2510.21834). Original code: `zijian678/restorelcc`
> (`utils/components.py`, `models/modeling_llama.py`).
> Our faithful reimpl: `ramp/llm/restorelcc.py` (fine-tuning-free core) and
> `ramp/llm/restorelcc_train.py` (the trained engine).

**Where it acts (transformer level).** On **attention head outputs** — the
activation that is the **input to `o_proj`**. That tensor is `(B, T, d)`;
reshaped to `(B, T, H, d_h)` it is the per-head output `z^{(l,h)} ∈ ℝ^{d_h}`
(d_h = 128). RestoreLCC adds, **per selected head**, a *constant* vector
`c^{(l,h)} ∈ ℝ^{d_h}` to that head's output:
`z̃ = z_pruned + c`. Because the same constant is added for every token, it is
folded into `o_proj.bias` (`W_o · c_full`), so **inference cost and sparsity are
unchanged** (`restorelcc.py::install_restorelcc`,
`restorelcc_train.py::TrainedHeadBias.fold_into_bias`).

### 4a. Lost-component extraction (Eqs. 2–4)
For a head, collect its output on calibration data for the **dense** and the
**pruned** model (the last token of each sequence; `obtain_act` in the original
uses `pyvene` to hook `o_proj.input`; our `restorelcc.collect_head_activations`
uses a forward-pre-hook). The activation loss is
```
ΔZ^{(l,h)} = Z_dense − Z_pruned ∈ ℝ^{N × d_h}            (Eq. 2)
ΔZ = U Σ Vᵀ  (SVD)                                       (Eq. 3)
c^{(l,h)} = Σ_{i<k} mean_t(U[:,i]) · σ_i · v_i           (Eq. 4)
```
`c` is the **rank-k truncation of the mean lost activation** in the SVD basis
(`restorelcc.py::_main_component_head`; our unit test confirms `rank=d_h` ⇒
`c = mean(ΔZ)`). The `v_i` are fixed "lost directions"; the coefficients are the
mean SVD projections.

### 4b. Contrastive probing → which heads to compensate  (the part you asked about)
Not every head helps when compensated ("Finding 2"). RestoreLCC selects the
**top-k heads** by a *probing* procedure (`utils/components.py::obtain_main_vecs`,
`train_probing_classifier`, `construct_alpaca`):

1. **Contrastive samples.** Each Alpaca example is `(question q, correct answer
   r⁺)`. A sentence encoder (MiniLM) embeds all answers; the **most similar wrong
   answer** to `r⁺` becomes the hard negative `r⁻`. → tuples `(q, r⁺, r⁻)`.
2. **Activations.** Collect, at the **last token**, three per-head activations:
   - `z_p^q` — the **pruned** model on the question only;
   - `z_d^{q+r⁺}` — the **dense** model on question+correct;
   - `z_d^{q+r⁻}` — the **dense** model on question+wrong.
   Form the **compensated** question activation `x_added = z_p^q + c` (pruned +
   the lost component from 4a).
3. **Probe classifier (per head).** Build paired representations and a label:
   - positive `m⁺ = [x_added, z_d^{q+r⁺}]` → label 1 (the compensated head
     *entails* the correct continuation);
   - negative `m⁻ = [x_added, z_d^{q+r⁻}]` → label 0 (contradicts the wrong one).
   A tiny `Linear→sigmoid` classifier is trained (BCE, 200 epochs) per head; the
   head's **importance score = validation accuracy** of its probe. Heads whose
   *compensated* activation best separates correct from incorrect are the ones
   worth restoring. Top-`k` (128/256/512) are selected.
   *(Our reimpl uses a cheaper proxy — rank heads by lost-activation **energy**
   `‖ΔZ_h‖`, identical across methods so it doesn't bias the comparison;
   `restorelcc.py::_select_topk_heads`. The contrastive-probing selection is the
   one place we deviate.)*

**How logits enter (the steering rationale, §3 of the paper).** To *show* that
re-injecting `c` restores predictive behavior, the paper uses **LogitLens**: it
projects a head's activation straight into vocabulary space,
```
p = LM_Head( LayerNorm( z · W_o^{(h)} ) ) ∈ ℝ^{|V|}        (Eq. 6)
```
and measures the **logit difference** `λ = p[correct_token] − p[wrong_token]` on
a yes/no task (BoolQ). For pruned heads `λ` collapses; after adding `c` it is
**restored to near the dense level**, and the *logit gain* `δλ = λ_recovered −
λ_pruned` is what identifies which heads/components carry discriminative
information. So: **logits (via LogitLens) are the diagnostic that the lost
component is the right "steering" direction; the probing classifier is the
operational head-selector built on the same compensated activations.**

### 4c. Magnitude training (the engine — our `restorelcc_train.py`)
With the directions `v_i` fixed (init from 4a), RestoreLCC **learns** the
per-direction magnitudes `β` and a bias `b` so the injected `c = Σ β_i v_i + b`
minimizes a **completion-only LM loss on Alpaca** (loss on the response tokens
only; prompt masked), **base frozen**, ~3 epochs, lr 1e-3. Because `V` is a full
orthonormal basis, `Σβ_i v_i + b` can be any vector — so the trained object is
effectively an **arbitrary learned per-head constant**, initialized at the mean
lost component. Implementation: a trainable constant added to each selected
head's `o_proj` input via a forward-pre-hook (`TrainedHeadBias`), gradients flow
to `β,b` only (base frozen, gradient checkpointing), then folded into
`o_proj.bias`. **This trained step is what makes RestoreLCC work** — the
fine-tuning-free constant alone hurt in our runs (§7).

---

## 5. LoRA / DoRA  (recovery)

> Hu et al., *LoRA* (2021); Liu et al., *DoRA* (2024). Code:
> `ramp/llm/lora_recover.py` via HuggingFace `peft`.

**Where it acts.** Adds a trainable **low-rank adapter** to *every* linear:
`W_eff = W + (α/r)·B A`, with `A ∈ ℝ^{r×d_in}`, `B ∈ ℝ^{d_out×r}`, rank `r=8`.
Targets all 7 projections (`q,k,v,o,gate,up,down`). **DoRA** additionally
decomposes `W` into magnitude × direction and applies LoRA to the direction.

**Pipeline.** `get_peft_model` freezes the (pruned) base and adds the adapters;
train on Alpaca (same completion-only loss as RestoreLCC), base frozen,
gradient-checkpointed, ~3 epochs, lr 1e-4. We keep adapters **unmerged** at eval
— merging would add `BA` (full rank, dense) into the sparse `W` and **destroy the
sparsity**. This is the known LoRA-vs-sparsity tension RestoreLCC was designed to
avoid (RestoreLCC adds only a bias).

**Reasoning.** LoRA is a *general* adapter: it can fit almost any residual
correction to the pruned model, not just a per-head constant. It is far more
expressive than RestoreLCC's constant — which is exactly why it dominates in our
results, and why it washes out the mask differences.

---

## 6. How a run is assembled

`ramp/llm/prune_llm.py::prune`:
```
calibrate (dense fwd: cache E[x], E[x²], and dense head activations)
   │
   ├─ mask:   wanda | ramp(_per_row|_global) | ramp_iterative | sparsegpt
   │
   └─ recover: none | restorelcc | restorelcc_trained | lora | dora | constant
```
Driver `ramp/llm/run_ramp.py` (`--mask`, `--selection`, `--compensator`, …),
evaluated on **WikiText-2 perplexity** and the **7-task commonsense zero-shot
suite** (boolq, rte, hellaswag, winogrande, arc_easy, arc_challenge, openbookqa)
via `lm-eval`. Headline metric = `zeroshot_avg`.

---

## 7. Results (all runs)

All on LLaMA-2-7B, C4 calibration (128×2048), Alpaca for trained recovery, 2
seeds for the GPU sweeps, mean reported. Headline = zero-shot accuracy (↑); PPL ↓.

### 7.1 Synthetic proof (CPU, `experiments/synthetic_proof.py`)
On a controlled dense layer with constant (recoverable) + varying weights, RAMP
prunes the recoverable weights Wanda keeps; after fitting the same constant
compensator, RAMP's reconstruction error is **~12% lower than Wanda's, 5/5 seeds**
at 50/65/80%. → the *mechanism* is sound when recoverable redundancy exists.

### 7.2 Tiny-model smoke (68M) — a regime artifact
On `llama-68m`, RestoreLCC and RAMP *hurt* WikiText PPL (158→168→184). Expected:
a toy model has no redundancy to exploit, 8 calibration sequences is far too few,
and PPL is the wrong metric for a constant compensator. **Correctness check, not
a performance signal.**

### 7.3 Fine-tuning-free RestoreLCC was harmful
With the *untrained* constant RestoreLCC, Wanda 50% went **6.9→7.8 PPL,
0.551→0.548 ZS** — it hurt, worse at higher sparsity. RAMP's mask still beat
Wanda's *under matched (global) selection*, but per-row Wanda (no recovery) beat
everything. → **the recovery must be trained.**

### 7.4 Trained RestoreLCC — the global-selection "tax"
Trained RestoreLCC works (Wanda 50%: 0.559→**0.583** ZS). Under **matched global
selection**, RAMP's score beats Wanda's and the margin **grows with sparsity**:

| RAMP − Wanda (both global, +trained RestoreLCC) | 50% | 60% | 65% |
|---|---|---|---|
| Δ zero-shot | +0.13 | +0.40 | **+1.18** |

But RAMP *loses* to standard **per-row** Wanda, purely because it pays the
**global-selection tax** (per-row→global costs Wanda −1.72 @65%, larger than
RAMP's +1.18 gain). Net @65%: ramp_global 0.4747 < wanda_per_row 0.4801.

### 7.5 The no-tax test — `ramp_per_row` vs `wanda_per_row` (+trained RestoreLCC)
Removing the tax (both per-row): a clean **crossover**.

| sparsity | ramp_per_row ZS / PPL | wanda_per_row ZS / PPL | Δ ZS |
|---|---|---|---|
| 50% | 0.5800 / **7.24** | **0.5840** / 7.33 | −0.40 |
| 60% | 0.5290 / **9.54** | **0.5311** / 10.00 | −0.21 |
| 65% | **0.4921** / **13.16** | 0.4801 / 14.07 | **+1.20** |
| 70% | **0.4376** / **23.17** | 0.4262 / 24.36 | **+1.14** |

**RAMP wins zero-shot at 65–70%** (clear, ~10σ given sd≈0.001) and **wins PPL at
every sparsity.** The Δ moves monotonically (−0.40 → +1.20). → recoverability-
aware pruning helps in the **high-sparsity** regime, *under RestoreLCC recovery*.

### 7.6 Field comparison (65/70%) — RAMP+RestoreLCC is not competitive
Bringing in the field (SparseGPT mask; LoRA/DoRA recovery), **65% sparsity**:

| rank | method | ZS | PPL |
|---|---|---|---|
| 1 | sparsegpt + LoRA | **0.5310** | 11.89 |
| 2 | sparsegpt + RestoreLCC | 0.5094 | 12.87 |
| 3 | wanda + LoRA | 0.5090 | 11.90 |
| 4 | wanda + DoRA | 0.5086 | 11.78 |
| 5 | **ramp + DoRA** | 0.5055 | **11.62** |
| 6 | **ramp + LoRA** | 0.5046 | 11.66 |
| 7 | ramp + RestoreLCC | 0.4921 | 13.16 |
| 8 | wanda + RestoreLCC | 0.4801 | 14.07 |

Two facts dominate: **(a) recovery ≫ mask** — LoRA beats RestoreLCC by ~+2.9 ZS
on the same Wanda mask; **(b) SparseGPT is a better mask than RAMP/Wanda.**

### 7.7 The decider — does RAMP's mask survive the strong recovery? (No.)
`ramp + LoRA/DoRA` vs the LoRA/DoRA field:

| at 65% | ramp+LoRA | wanda+LoRA | sparsegpt+LoRA |
|---|---|---|---|
| zero-shot | 0.5046 | 0.5090 | **0.5310** |
| at 70% | 0.4779 | 0.4808 | **0.4904** |

**Under LoRA/DoRA, RAMP's mask advantage vanishes** — it slightly *loses* to
Wanda (−0.44 @65%, −0.29 @70% = tie within noise) and clearly loses to SparseGPT.
The earlier RAMP-beats-Wanda win existed **only** under the weak (RestoreLCC)
recovery; a strong adapter repairs the model regardless of which weights were
pruned, washing out the mask choice. **One genuine positive:** ramp+LoRA/DoRA has
the **best PPL** at both sparsities — RAMP preserves language-modeling quality
best, but that does not convert to task accuracy.

### 7.8 Verdict
As a *better pruning method*, RAMP is **not competitive** on the standard
strong-recovery setup: `ramp+LoRA ≤ wanda+LoRA < sparsegpt+LoRA`. The honest,
well-controlled finding is:

> **Recoverability-aware pruning improves over Wanda only when paired with a weak
> (constant) compensator; under standard PEFT recovery (LoRA/DoRA) the choice of
> pruning criterion is washed out, and a strong adapter — on a SparseGPT mask —
> dominates. RAMP yields the best perplexity but not the best task accuracy.**

The dominant empirical signal across *every* experiment is that **recovery
matters far more than the mask**, which points any future work toward the
*recovery* side (e.g. recoverability-guided adapter placement / budgeting) rather
than the pruning criterion.

---

## Appendix — code map

| concept | file |
|---|---|
| target enumeration | `ramp/llm/prune_llm.py::_all_linears`, `model_loader.py::find_layers` |
| Wanda / RAMP scores + selection | `ramp/llm/hooks.py::WrappedRAMP`, `ramp/baselines.py` |
| RAMP score (derivation) | `ramp/recoverability.py::recoverability_score` |
| RAMP closed loop | `ramp/joint_prune.py::JointPruner` |
| SparseGPT | `ramp/llm/sparsegpt.py` |
| RestoreLCC (fine-tuning-free) | `ramp/llm/restorelcc.py` |
| RestoreLCC (trained engine) | `ramp/llm/restorelcc_train.py` |
| LoRA / DoRA | `ramp/llm/lora_recover.py` |
| driver / experiment glue | `ramp/llm/run_ramp.py`, `scripts/run_*.sh` |
| results CSVs | `results/tables/{perrow,field,trained}_s*.csv` |

---

## 8. Data-flow diagrams (transformer level)

### Common decoder block (where everything plugs in)
```
 residual x ─┬─────────────────────────────────────────────► (+) ──► ...
             │                                                 ▲
             ▼                                                 │
   ┌───────────────── Multi-Head Attention ─────────────────┐ │
   │ x─►[q_proj][k_proj][v_proj]─►attn─►concat heads = Z ───►[o_proj]─►┘
   │      (prune)     (prune)            (H×d_h)   ▲  (prune)
   │                                              │
   │                              RestoreLCC adds c^(l,h) here
   │                              (per head, folded into o_proj.bias)
   └─────────────────────────────────────────────────────────┘
   ┌──────────────────────── MLP ────────────────────────────┐
   │ x ─►[gate_proj]·[up_proj] ─► SiLU·⊙ ─► [down_proj] ─► (+)│
   │        (prune)   (prune)                 (prune)         │
   └─────────────────────────────────────────────────────────┘
   LoRA/DoRA: a trainable BA adapter is added in parallel to EVERY [proj] above.
```

### Wanda (mask)
```
calib:  x ─►[W]─►y     hook: E[x_j²] per input column
score:  S_ij = |W_ij| · √E[x_j²]
keep :  per ROW i → top-(1−s) columns           W ← W ⊙ mask   (no weight update)
```

### SparseGPT (mask + reconstruction), per block, columns left→right
```
H = Σ_t x_t x_tᵀ           (input Hessian, d_in×d_in) ;  Hinv = chol_inv(H)
for column j:
    saliency_·j = W_·j² / [Hinv]_jj²
    zero lowest-saliency weights in this column
    W[:, j+1:] -= (err_j / [Hinv]_jj) · Hinv[j, j+1:]      ◄ repair survivors
pruned+reconstructed block ─► feeds next block
```

### RAMP (mask) — Wanda with RMS→std
```
calib:  hook E[x_j] AND E[x_j²]
score:  S_ij = |W_ij| · √(E[x_j²] − ρ_i·E[x_j]²)  =  |W_ij|·std(x_j)   (ρ=1)
        DC channel (std≈0) ─► score 0 ─► pruned  (compensator rebuilds the const)
keep :  per-row (no tax)   |   global (ρ_i shifts budget across rows; pays tax)
iterative: prune Δs ─► fit compensator ─► measure residual ─► protect ─► repeat
```

### RestoreLCC (recovery, per attention head)
```
        dense  model ─► z_dense^(l,h) ┐
                                       ├─ ΔZ = z_dense − z_pruned  (N×d_h)
        pruned model ─► z_pruned^(l,h)┘
ΔZ = UΣVᵀ  ─► fixed directions v_i ;  c₀ = Σ_{i<k} mean(U_i)·σ_i·v_i   (Eqs 3–4)

probe (head select):                       logit diagnostic (LogitLens):
  x_added = z_p^q + c                         p = LM_Head(LN(z·W_o^h))
  clf([x_added, z_d^{q+r⁺}])=1                 λ = p[correct] − p[wrong]
  clf([x_added, z_d^{q+r⁻}])=0                 δλ = λ_recovered − λ_pruned
  head score = clf accuracy → top-k          (shows c steers toward correct tok)

train (engine):  learn β,b   c = Σ β_i v_i + b   (Alpaca, completion-only, frozen)
inject:          z̃ = z_pruned + c   ⟹   o_proj.bias += W_o · c_full   (free @ infer)
```

### LoRA / DoRA (recovery)
```
each linear:  y = x Wᵀ                      (W frozen, sparse)
           + (α/r)·x (B A)ᵀ                 (A:r×d_in, B:d_out×r — trainable)
train A,B on Alpaca LM loss (base frozen, gradient-checkpointed)
keep UNMERGED at eval (merging BA into W refills zeros → destroys sparsity)
DoRA: W = m · (W/||W||); LoRA applied to the direction, magnitude m trained too
```

---

## 9. One-page results summary (paper/slide ready)

**Setup.** LLaMA-2-7B · C4 calibration (128×2048) · Alpaca for trained recovery ·
WikiText-2 PPL + 7-task 0-shot (lm-eval) · 2 seeds, mean.

### Headline field table (zero-shot accuracy ↑ / WikiText-2 PPL ↓)
```
                         ── 65% sparsity ──     ── 70% sparsity ──
 method                    ZS↑     PPL↓           ZS↑     PPL↓
 ─────────────────────────────────────────────────────────────────
 sparsegpt + LoRA        0.5310   11.89   ★      0.4904   15.85   ★   ← best
 wanda     + LoRA        0.5090   11.90          0.4808   15.80
 wanda     + DoRA        0.5086   11.78          0.4795   15.75
 RAMP      + LoRA        0.5046   11.66 (bestPPL)0.4779   15.53 (bestPPL)
 RAMP      + DoRA        0.5055   11.62 (bestPPL)0.4776   15.49 (bestPPL)
 sparsegpt + RestoreLCC  0.5094   12.87          0.4529   16.95
 RAMP      + RestoreLCC  0.4921   13.16          0.4376   23.17
 wanda     + RestoreLCC  0.4801   14.07          0.4262   24.36
```

### Two effects, ranked
```
 RECOVERY dominates the MASK:   LoRA/DoRA  ≫  RestoreLCC   (~+2.9 ZS, same mask)
 MASK ranking (under RestoreLCC): SparseGPT > RAMP > Wanda
 Under LoRA, mask differences ≈ wash out:  RAMP ≲ Wanda < SparseGPT
```

### The RAMP crossover — ZS(ramp_per_row) − ZS(wanda_per_row), +trained RestoreLCC
```
 Δ ZS
 +1.2 |                                   ●65   ●70      RAMP wins (high sparsity)
 +0.8 |
 +0.4 |
  0.0 |─────────────────────────────·crossover≈62%──────────────
 -0.4 |   ●50              ●60                              RAMP loses (low sparsity)
      +-------+-----------+-----------+-----------+
        50%       60%         65%         70%
 (RAMP also wins PPL at ALL sparsities under RestoreLCC.)
```

### One-line takeaways
- ✅ RAMP's score **is** a better importance criterion than Wanda's — margin
  **grows with sparsity** — *when paired with a weak (constant) compensator.*
- ✅ RAMP gives the **best perplexity** in the field (every sparsity, LoRA/DoRA).
- ❌ Under the **strong** recovery (LoRA/DoRA) the mask choice washes out: RAMP
  **does not beat** Wanda/SparseGPT on zero-shot. **sparsegpt+LoRA is best.**
- ➡️ The dominant lever is **recovery, not the mask** → future work belongs on the
  recovery side (recoverability-guided adapter placement/budget).
