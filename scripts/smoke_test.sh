#!/bin/bash
#SBATCH --job-name=ramp_smoke
#SBATCH --account=def-mageed
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=results/logs/smoke_%j.out
#SBATCH --error=results/logs/smoke_%j.err
#
# Tiny end-to-end smoke on JackFram/llama-68m (real LLaMA arch): verifies the
# full pipeline (calibrate -> mask -> RestoreLCC per-head SVD compensation ->
# o_proj bias install -> WikiText-2 PPL) for the three headline configs before
# any multi-hour LLaMA-7B job.

export RAMP_JOB_SCRIPT=/home/himishra/Projects/PruningMethods/scripts/smoke_test.sh
export RAMP_JOB_ARGS="$*"
source /home/himishra/Projects/PruningMethods/scripts/_env.sh

run () {  # mask compensator
    echo "================ smoke: mask=$1 comp=$2 ================"
    python -m ramp.llm.run_ramp \
        --model JackFram/llama-68m \
        --mask "$1" --compensator "$2" --rank 8 \
        --sparsity 0.5 --selection global \
        --calib_source c4 --nsamples 8 --seqlen 256 --eval_seqlen 256 \
        --torch_dtype float32 --eval_ppl \
        --results_csv results/tables/smoke.csv \
        || { echo "smoke FAILED for mask=$1 comp=$2"; exit 1; }
}

run wanda none
run wanda restorelcc
run ramp  restorelcc
# iterative closed-loop mask (extra args: small per-round step + sample buffer)
echo "================ smoke: mask=ramp_iterative comp=restorelcc ================"
python -m ramp.llm.run_ramp \
    --model JackFram/llama-68m \
    --mask ramp_iterative --compensator restorelcc --rank 8 \
    --iter_rank 8 --delta_s 0.1 --sample_size 256 \
    --sparsity 0.5 --selection global \
    --calib_source c4 --nsamples 8 --seqlen 256 --eval_seqlen 256 \
    --torch_dtype float32 --eval_ppl \
    --results_csv results/tables/smoke.csv \
    || { echo "smoke FAILED for ramp_iterative"; exit 1; }
echo "All smoke configurations passed."
