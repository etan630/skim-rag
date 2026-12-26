#!/bin/bash
# Submit ablation runs on PACE ICE. Activate a cluster-accessible venv first.
set -euo pipefail

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$(command -v python)"
HF_CACHE="${HF_HOME:-$SCRIPT_DIR/hf_cache}"
LIMIT=500

submit() {
    local job_name="$1"
    local study="$2"
    local dataset="$3"
    local run_command
    printf -v run_command '%q ' "$PYTHON" "$SCRIPT_DIR/scripts/run_ablation.py" \
        --study "$study" --dataset "$dataset" --limit "$LIMIT" \
        --output-dir "$SCRIPT_DIR/runs/ablation"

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
        --chdir="$SCRIPT_DIR"
        --export=ALL,HF_HOME="$HF_CACHE",PYTHONPATH="$SCRIPT_DIR"
        --wrap="$run_command"
    )

    if [[ $DRY_RUN -eq 1 ]]; then
        printf '[dry-run] '
        printf '%q ' "${sbatch_cmd[@]}"
        printf '\n'
    else
        "${sbatch_cmd[@]}"
    fi
}

if [[ $DRY_RUN -eq 0 ]]; then
    mkdir -p "$SCRIPT_DIR/logs" "$HF_CACHE"
fi

submit "components_triviaqa" components triviaqa
submit "components_hotpotqa" components hotpotqa
submit "sent_ratio_triviaqa" sentence_ratio triviaqa
submit "sent_ratio_hotpotqa" sentence_ratio hotpotqa
submit "tok_ratio_triviaqa" token_ratio triviaqa
submit "tok_ratio_hotpotqa" token_ratio hotpotqa
