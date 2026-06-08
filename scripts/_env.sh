#!/bin/bash
# Compute Canada environment setup — sourced by every job script in this repo.
# Matches the convention used by the sibling FWanda / long_context_discourse
# projects: module-pure StdEnv, shared project venv, HF cache on project storage.

set -euo pipefail

module purge
module load StdEnv/2023 python/3.11 arrow/21.0.0

source /project/def-mageed/himishra/venv/bin/activate

export HF_HOME=/project/def-mageed/himishra/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export RAMP_ROOT=/home/himishra/Projects/PruningMethods
cd "$RAMP_ROOT"
export PYTHONPATH="$RAMP_ROOT:${PYTHONPATH:-}"

# Fail-fast GPU health guard. Some `fir` nodes advertise a healthy H100 to Slurm
# (state=mix, reason=none) but have a broken CUDA driver — torch.cuda is then
# unavailable and a 7B load crashes minutes in. Slurm keeps assigning them and
# in-job `scontrol requeue` is not honoured here, so instead we record the bad
# node and auto-resubmit a fresh job that EXCLUDES every known-bad node, until it
# lands on a healthy GPU. Job scripts export RAMP_JOB_SCRIPT / RAMP_JOB_ARGS.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "[_env] node=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        BADFILE="$RAMP_ROOT/results/bad_nodes.txt"
        echo "$(hostname)" >> "$BADFILE"
        EXCL=$(sort -u "$BADFILE" | paste -sd,)
        NEXCL=$(sort -u "$BADFILE" | wc -l)
        echo "[_env] ERROR: CUDA not usable on $(hostname); known-bad nodes: $EXCL"
        if [ -n "${RAMP_JOB_SCRIPT:-}" ] && [ "$NEXCL" -le 15 ]; then
            echo "[_env] resubmitting $RAMP_JOB_SCRIPT ${RAMP_JOB_ARGS:-} excluding $EXCL"
            sbatch --exclude="$EXCL" "$RAMP_JOB_SCRIPT" ${RAMP_JOB_ARGS:-} || true
        else
            echo "[_env] NOT resubmitting (RAMP_JOB_SCRIPT unset or >15 bad nodes)."
        fi
        exit 1
    fi
    echo "[_env] GPU OK: $(nvidia-smi -L 2>/dev/null | head -1)"
fi
