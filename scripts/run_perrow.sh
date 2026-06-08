#!/bin/bash
#SBATCH --job-name=ramp_perrow
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/perrow_%j.out
#SBATCH --error=results/logs/perrow_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# THE NO-TAX TEST: does RAMP's recoverability score beat Wanda when BOTH use
# per-row selection (so RAMP pays no global-selection tax)? All + trained
# RestoreLCC, one sparsity, two seeds. Headline = zeroshot_avg.
#
#   wanda_per_row   + trained   (strongest baseline)
#   ramp_per_row    + trained   (RAMP score, per-row, NO tax  <-- the test)
#   ramp_global     + trained   (reference: RAMP score, global, pays the tax)
#
# Win condition: ramp_per_row > wanda_per_row beyond seed noise.
# Usage: sbatch scripts/run_perrow.sh [SPARSITY] [MODEL] [TOPK]

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_perrow.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

SPARSITY="${1:-0.6}"
MODEL="${2:-meta-llama/Llama-2-7b-hf}"
TOPK="${3:-256}"
CSV="results/tables/perrow_s${SPARSITY}.csv"

run () {  # mask selection
    python -m ramp.llm.run_ramp \
        --model "$MODEL" --sparsity "$SPARSITY" --use_flash \
        --calib_source c4 --nsamples 128 --seqlen 2048 --seed "$SEED" \
        --mask "$1" --selection "$2" \
        --compensator restorelcc_trained --rank 10 --topk_heads "$TOPK" \
        --lcc_data data/alpaca_2000/train.pt --lcc_epochs 3 --lcc_lr 1e-3 \
        --lcc_batch 4 --lcc_seqlen 256 \
        --eval_ppl --eval_zero_shot --results_csv "$CSV"
}

for SEED in 0 1; do
    echo "################## SEED $SEED  (sparsity=$SPARSITY) ##################"
    run wanda per_row
    run ramp  per_row
    run ramp  global
done

echo "==================================================================="
echo "  PER-ROW (NO-TAX) HEADLINE (sparsity=$SPARSITY, mean over seeds) -> $CSV"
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
