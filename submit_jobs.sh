#!/bin/bash
# Submit all SKIM experiment runs as separate SLURM jobs on PACE ICE.
# Usage:
#   bash submit_jobs.sh            # submit everything
#   bash submit_jobs.sh --dry-run  # just print the sbatch commands

DRY_RUN=0
[[ "$1" == "--dry-run" ]] && DRY_RUN=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$(which python)"
HF_CACHE="$SCRIPT_DIR/hf_cache"
LIMIT=500

submit() {
    local job_name="$1"
    local study="$2"
    local dataset="$3"

    local sbatch_cmd=(
        sbatch
        --job-name="skim_${job_name}"
        --output="$SCRIPT_DIR/logs/${job_name}_%j.out"
        --error="$SCRIPT_DIR/logs/${job_name}_%j.err"
        --partition=ice-gpu
        --gres=gpu:1
        --mem=32G
        --cpus-per-task=4
        --time=4:00:00
        --export=ALL,HF_HOME="$HF_CACHE",PYTHONPATH="$SCRIPT_DIR"
        --wrap="$VENV $SCRIPT_DIR/scripts/run_ablation.py --study $study --dataset $dataset --limit $LIMIT"
    )

    if [[ $DRY_RUN -eq 1 ]]; then
        echo "[dry-run] ${sbatch_cmd[*]}"
    else
        "${sbatch_cmd[@]}"
    fi
}

mkdir -p "$SCRIPT_DIR/logs"
mkdir -p "$HF_CACHE"

echo "Submitting SKIM jobs (limit=$LIMIT per dataset)..."

# Component ablation — the main results table
submit "components_triviaqa"   components   triviaqa
submit "components_hotpotqa"   components   hotpotqa

# Sentence keep-ratio sweep
submit "sent_ratio_triviaqa"   sentence_ratio   triviaqa
submit "sent_ratio_hotpotqa"   sentence_ratio   hotpotqa

# Token keep-ratio sweep
submit "tok_ratio_triviaqa"    token_ratio   triviaqa
submit "tok_ratio_hotpotqa"    token_ratio   hotpotqa

echo "Done. Check job status with: squeue -u \$USER"
echo "Logs will appear in: $SCRIPT_DIR/logs/"
