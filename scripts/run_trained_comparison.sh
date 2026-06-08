#!/bin/bash
#SBATCH --job-name=ramp_trained
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/trained_%j.out
#SBATCH --error=results/logs/trained_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# THE DECIDER: masks under *trained* RestoreLCC (Alpaca, 3 epochs, base frozen),
# at ONE sparsity, over TWO seeds (to separate signal from ~0.3pt eval noise).
# Headline = zeroshot_avg; PPL secondary.
#
#   wanda (per-row) | wanda (global) | RAMP | RAMP (iterative)   -- each + trained RestoreLCC
#
# RAMP wins only if it clearly beats wanda_per_row+trained beyond seed noise.
# Usage: sbatch scripts/run_trained_comparison.sh [SPARSITY] [MODEL] [TOPK]

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_trained_comparison.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

SPARSITY="${1:-0.6}"
MODEL="${2:-meta-llama/Llama-2-7b-hf}"
TOPK="${3:-256}"
CSV="results/tables/trained_s${SPARSITY}.csv"

run () {  # mask selection [extra args...]
    local mask="$1"; local sel="$2"; shift 2
    python -m ramp.llm.run_ramp \
        --model "$MODEL" --sparsity "$SPARSITY" --use_flash \
        --calib_source c4 --nsamples 128 --seqlen 2048 --seed "$SEED" \
        --mask "$mask" --selection "$sel" \
        --compensator restorelcc_trained --rank 10 --topk_heads "$TOPK" \
        --lcc_data data/alpaca_2000/train.pt --lcc_epochs 3 --lcc_lr 1e-3 \
        --lcc_batch 4 --lcc_seqlen 256 \
        --eval_ppl --eval_zero_shot --results_csv "$CSV" "$@"
}

for SEED in 0 1; do
    echo "################## SEED $SEED  (sparsity=$SPARSITY) ##################"
    run wanda          per_row
    run wanda          global
    run ramp           global
    run ramp_iterative global --iter_rank 16 --delta_s 0.05 --sample_size 512
done

echo "==================================================================="
echo "  TRAINED-RECOVERY HEADLINE (sparsity=$SPARSITY, mean over seeds)  -> $CSV"
echo "==================================================================="
python - "$CSV" <<'PY'
import csv, sys, statistics as st
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1])))
agg = defaultdict(lambda: {"zs": [], "ppl": []})
for r in rows:
    if r["zeroshot_avg"]:
        agg[r["method"]]["zs"].append(float(r["zeroshot_avg"]))
    if r["wikitext2_ppl"]:
        agg[r["method"]]["ppl"].append(float(r["wikitext2_ppl"]))
print(f"{'method':<34}{'ZS_mean':>9}{'ZS_sd':>8}{'PPL_mean':>10}{'n':>4}")
print("-"*65)
for m, d in sorted(agg.items(), key=lambda kv: -st.mean(kv[1]['zs'] or [0])):
    zs, ppl = d["zs"], d["ppl"]
    sd = st.pstdev(zs) if len(zs) > 1 else 0.0
    print(f"{m:<34}{st.mean(zs):>9.4f}{sd:>8.4f}{st.mean(ppl):>10.3f}{len(zs):>4}")
PY
