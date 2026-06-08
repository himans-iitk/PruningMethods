#!/bin/bash
#SBATCH --job-name=ramp_field
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/field_%j.out
#SBATCH --error=results/logs/field_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# FIELD COMPARISON: RAMP vs the field (other pruners + other recovery methods),
# at ONE sparsity, two seeds. All masks per-row (no tax); RestoreLCC trained.
# Headline = zeroshot_avg.
#
#   ramp_per_row + RestoreLCC   <-- OUR METHOD
#   wanda_per_row + RestoreLCC | + LoRA | + DoRA     (Wanda vs each recovery)
#   sparsegpt    + RestoreLCC | + LoRA               (the other SOTA pruner)
#
# Answers: does RAMP beat (a) Wanda under the standard PEFT recovery (LoRA/DoRA),
# and (b) the SparseGPT pruner under matched recovery?
# Usage: sbatch scripts/run_field.sh [SPARSITY] [MODEL]

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_field.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

SPARSITY="${1:-0.65}"
MODEL="${2:-meta-llama/Llama-2-7b-hf}"
CSV="results/tables/field_s${SPARSITY}.csv"

COMMON="--model $MODEL --sparsity $SPARSITY --use_flash \
        --calib_source c4 --nsamples 128 --seqlen 2048 \
        --lcc_data data/alpaca_2000/train.pt --lcc_epochs 3 \
        --lcc_batch 4 --lcc_seqlen 256 \
        --eval_ppl --eval_zero_shot --results_csv $CSV"
RLCC="--rank 10 --topk_heads 256 --lcc_lr 1e-3"
LORA="--lora_r 8 --lora_lr 1e-4"

for SEED in 0 1; do
    echo "################## SEED $SEED  (sparsity=$SPARSITY) ##################"
    # our method
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask ramp  --selection per_row --compensator restorelcc_trained $RLCC
    # Wanda + each recovery
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask wanda --selection per_row --compensator restorelcc_trained $RLCC
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask wanda --selection per_row --compensator lora $LORA
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask wanda --selection per_row --compensator dora $LORA
    # SparseGPT + recovery
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask sparsegpt --compensator restorelcc_trained $RLCC
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --mask sparsegpt --compensator lora $LORA
done

echo "==================================================================="
echo "  FIELD HEADLINE (sparsity=$SPARSITY, mean over seeds)  -> $CSV"
echo "==================================================================="
python - "$CSV" <<'PY'
import csv, sys, statistics as st
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1])))
agg = defaultdict(lambda: {"zs": [], "ppl": []})
for r in rows:
    if r["zeroshot_avg"]: agg[r["method"]]["zs"].append(float(r["zeroshot_avg"]))
    if r["wikitext2_ppl"]: agg[r["method"]]["ppl"].append(float(r["wikitext2_ppl"]))
print(f"{'method':<36}{'ZS_mean':>9}{'ZS_sd':>8}{'PPL':>9}{'n':>4}")
print("-"*66)
for m, d in sorted(agg.items(), key=lambda kv: -st.mean(kv[1]['zs'] or [0])):
    zs = d["zs"]; sd = st.pstdev(zs) if len(zs) > 1 else 0.0
    print(f"{m:<36}{st.mean(zs):>9.4f}{sd:>8.4f}{st.mean(d['ppl']):>9.2f}{len(zs):>4}")
PY
