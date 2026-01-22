#!/usr/bin/env bash
set -e

# Optional: activate venv if you use it
# source .venv/bin/activate

export OUT_ROOT="outputs/experiments"
export CENTRAL_DIR="central_outputs"
export FED_DIR="fed_outputs"

python3 src_new/evaluate_saved.py
python3 src_new/run_experiments.py

echo "Done. Check outputs/experiments/experiment_results.csv"
