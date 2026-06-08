#!/bin/bash
# CPU-only synthetic proof — no GPU/SLURM needed. Runnable on a login node.
# Demonstrates RAMP beating Wanda once a compensator is in the loop, across
# seeds, and writes a results CSV.

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python -m experiments.synthetic_proof \
    --sparsity 0.65 --rank 8 --seeds 10 --verbose \
    --results_csv results/tables/synthetic.csv

echo "---- sparsity sweep ----"
for s in 0.50 0.60 0.65 0.70 0.80; do
    python -m experiments.synthetic_proof --sparsity "$s" --rank 8 --seeds 5 \
        --results_csv results/tables/synthetic_sweep.csv | tail -1
done
