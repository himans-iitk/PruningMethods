# Running the authors' *full* trained RestoreLCC (bridge)

`ramp/llm/restorelcc.py` reimplements the **fine-tuning-free core** of RestoreLCC
(per-head rank-k lost-component compensation, Eqs. 2–4), which is what the C4→
WikiText-2 comparison uses. The authors' *full* method additionally:

1. selects top-k attention heads by **contrastive probing** (task-labeled
   pos/neg pairs, `utils/components.py`), and
2. **trains** per-direction magnitudes `attn_v` + bias `attn_b` on Alpaca with a
   completion-only LM loss (`models/modeling_llama.py`, lines 258–401).

Both need instruction data (Alpaca), so they live outside the C4-only comparison.
To reproduce the paper's trained numbers, run the authors' repo directly:

```bash
# 1. Clone (already cloned at /tmp/restorelcc during setup)
git clone https://github.com/zijian678/restorelcc.git
cd restorelcc
pip install -r requirements.txt          # pyvene, trl, sentence-transformers, lm_eval

# 2. Produce a Wanda-pruned LLaMA-7B checkpoint at 50% (use the Wanda repo, or
#    our pruner with --save_dir), pass its path as --pruned_model_path.
python -m ramp.llm.run_ramp --model huggyllama/llama-7b \
    --mask wanda --compensator none --sparsity 0.5 \
    --save_dir ./wanda_pruned_llama_7B_50 --eval_ppl

# 3. Train RestoreLCC on the pruned checkpoint (their entry point).
python RestoreLCC_train.py \
    --base_model_name llama_7B \
    --pruned_model_path ./wanda_pruned_llama_7B_50 \
    --spec_task alpaca --num_train_samples 2000 \
    --lr 1e-3 --num_epoch 3 --use_topk_heads 256
```

Key args (from their `train.sh`): `--lr` (1e-3…1e-5), `--num_epoch`,
`--use_topk_heads` (128/256/512). Their `eval_new.py` reports the zero-shot
commonsense suite; add a WikiText-2 PPL pass to compare on our metric.

### Why our reimplementation is faithful where it matters
For pure activation matching (no task loss), the optimal per-direction magnitudes
collapse to the **mean projection coefficients** — exactly `c_h = Σ mean(U[:,i])
S_i V_i`. So our installed component equals the authors' *initialization* of the
learned component; training then refines it toward a task objective. Our
`tests/test_restorelcc.py` checks `rank-full c_h == mean(dZ)` and exact recovery
of a constant loss at rank 1.
