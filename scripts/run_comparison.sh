#!/bin/bash
#SBATCH --job-name=ramp_compare
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/compare_%j.out
#SBATCH --error=results/logs/compare_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# Controlled prune+recover comparison on LLaMA-7B at ONE sparsity. All configs:
# same C4 calibration, same WikiText-2 + commonsense (RestoreLCC suite) eval.
# Headline metric = zeroshot_avg (RestoreLCC's metric); PPL secondary.
#
#   1. Wanda (per-row)      + none         anchor: reproduces the literature (~6.9 PPL)
#   2. Wanda (global)       + none         matched-selection Wanda baseline
#   3. Wanda (global)       + RestoreLCC   SOTA recovery on Wanda (top-k heads)
#   4. RAMP                 + constant     SELF-CONSISTENT RAMP (own compensator)
#   5. RAMP                 + RestoreLCC   RAMP mask + SOTA recovery (mask transfer)
#   6. RAMP (iterative)     + RestoreLCC   full closed-loop mask + SOTA recovery
#
# Isolation: 2->3 = value of RestoreLCC; 3->5 = value of RAMP's mask (matched
# global selection + same recovery); 5->6 = value of the iterative loop;
# 4 = the principled RAMP whose score and recovery use the SAME compensator.
#
# Usage: sbatch scripts/run_comparison.sh [SPARSITY] [MODEL] [TOPK]
#   defaults: 0.5  meta-llama/Llama-2-7b-hf  256

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_comparison.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

SPARSITY="${1:-0.5}"
MODEL="${2:-meta-llama/Llama-2-7b-hf}"
TOPK="${3:-256}"
CSV="results/tables/comparison_s${SPARSITY}.csv"

COMMON="--model $MODEL --sparsity $SPARSITY --use_flash \
        --calib_source c4 --nsamples 128 --seqlen 2048 \
        --eval_ppl --eval_zero_shot --results_csv $CSV"

echo "############ 1/6  Wanda (per-row) + none  [anchor] ############"
python -m ramp.llm.run_ramp $COMMON --mask wanda --selection per_row --compensator none

echo "############ 2/6  Wanda (global) + none ############"
python -m ramp.llm.run_ramp $COMMON --mask wanda --selection global  --compensator none

echo "############ 3/6  Wanda (global) + RestoreLCC (top-$TOPK) ############"
python -m ramp.llm.run_ramp $COMMON --mask wanda --selection global \
    --compensator restorelcc --rank 10 --topk_heads $TOPK

echo "############ 4/6  RAMP + constant  [self-consistent] ############"
python -m ramp.llm.run_ramp $COMMON --mask ramp --selection global --compensator constant

echo "############ 5/6  RAMP + RestoreLCC (top-$TOPK) ############"
python -m ramp.llm.run_ramp $COMMON --mask ramp --selection global \
    --compensator restorelcc --rank 10 --topk_heads $TOPK

echo "############ 6/6  RAMP (iterative) + RestoreLCC (top-$TOPK) ############"
python -m ramp.llm.run_ramp $COMMON --mask ramp_iterative --selection global \
    --compensator restorelcc --rank 10 --topk_heads $TOPK \
    --iter_rank 16 --delta_s 0.05 --sample_size 512

echo "==================================================================="
echo "  HEADLINE TABLE (sparsity=$SPARSITY)  -> $CSV"
echo "==================================================================="
python - "$CSV" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(f"{'method':<26}{'sparsity':>9}{'zeroshot_avg':>14}{'wikitext2_ppl':>15}")
print("-"*64)
for r in sorted(rows, key=lambda r: -(float(r['zeroshot_avg']) if r['zeroshot_avg'] else 0)):
    print(f"{r['method']:<26}{r['sparsity']:>9}{r['zeroshot_avg'] or '-':>14}{r['wikitext2_ppl'] or '-':>15}")
PY
