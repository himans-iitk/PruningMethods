#!/bin/bash
#SBATCH --job-name=ramp_lora
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/ramplora_%j.out
#SBATCH --error=results/logs/ramplora_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# THE DECIDER: the missing column — RAMP's mask under the STRONG recovery
# (LoRA / DoRA). Appends to the existing field_s{S}.csv so the final table ranks
# RAMP+LoRA/DoRA against wanda/sparsegpt + LoRA/DoRA that we already ran.
#
#   ramp_per_row + LoRA   |   ramp_per_row + DoRA      (2 seeds)
#
# Win condition: ramp_per_row+LoRA >= wanda_per_row+LoRA, and ideally contends
# with sparsegpt+LoRA. If it ties/loses, RAMP's mask edge does not survive the
# strong recovery.
# Usage: sbatch scripts/run_ramp_lora.sh [SPARSITY] [MODEL]

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_ramp_lora.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

SPARSITY="${1:-0.65}"
MODEL="${2:-meta-llama/Llama-2-7b-hf}"
CSV="results/tables/field_s${SPARSITY}.csv"

COMMON="--model $MODEL --sparsity $SPARSITY --use_flash \
        --calib_source c4 --nsamples 128 --seqlen 2048 \
        --mask ramp --selection per_row \
        --lcc_data data/alpaca_2000/train.pt --lcc_epochs 3 \
        --lcc_batch 4 --lcc_seqlen 256 --lora_r 8 --lora_lr 1e-4 \
        --eval_ppl --eval_zero_shot --results_csv $CSV"

for SEED in 0 1; do
    echo "################## SEED $SEED  (sparsity=$SPARSITY) ##################"
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --compensator lora
    python -m ramp.llm.run_ramp $COMMON --seed $SEED --compensator dora
done

echo "==================================================================="
echo "  FULL FIELD TABLE incl. RAMP+LoRA/DoRA (sparsity=$SPARSITY) -> $CSV"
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
