#!/bin/bash
#SBATCH --job-name=ramp_main
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=results/logs/main_%j.out
#SBATCH --error=results/logs/main_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=himanshum4444@gmail.com
#
# Single config on LLaMA-7B. Usage:
#   sbatch scripts/run_main.sh <mask> <compensator> <sparsity> [model]
#   e.g. sbatch scripts/run_main.sh ramp restorelcc 0.5 huggyllama/llama-7b

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/run_main.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

MASK="${1:-ramp}"
COMP="${2:-restorelcc}"
SPARSITY="${3:-0.5}"
MODEL="${4:-meta-llama/Llama-2-7b-hf}"

python -m ramp.llm.run_ramp \
    --model "$MODEL" \
    --mask "$MASK" --compensator "$COMP" --rank 10 \
    --sparsity "$SPARSITY" --selection global --use_flash \
    --calib_source c4 --nsamples 128 --seqlen 2048 \
    --eval_ppl --eval_zero_shot \
    --results_csv results/tables/main_results.csv
