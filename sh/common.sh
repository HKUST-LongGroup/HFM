#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
ROOT_PATH="${ROOT_PATH:-./data/few-shot-learning-dataset}"
MODEL="${MODEL:-meru}"
BACKBONE="${BACKBONE:-ViT-B/16}"
SHOTS="${SHOTS:-16}"
SEEDS="${SEEDS:-1}"
DATASETS="${DATASETS:-fgvc eurosat dtd sun397 ucf101 stanford_cars imagenet oxford_flowers food101 oxford_pets caltech101}"
ENTAIL_WEIGHT="${ENTAIL_WEIGHT:-0.1}"
N_ITERS="${N_ITERS:-400}"
MAX_EPOCHS="${MAX_EPOCHS:-200}"
FLOW_EPOCHS="${FLOW_EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"
STEPSIZE="${STEPSIZE:-0.1}"
MAX_STEPS="${MAX_STEPS:-10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-.}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
run() {
    printf '%q ' "$@"; printf '\n'
    if [[ "${DRY_RUN:-0}" != 1 ]]; then "$@"; fi
}
configure_run() {
    local backbone_tag="${BACKBONE//\//-}"
    local run_id="${MODEL}_${backbone_tag}_${SHOTS}shot_${dataset}_ew${ENTAIL_WEIGHT}_seed${seed}"
    save_path="${ALIGNMENT_DIR:-${OUTPUT_ROOT}/exp/${run_id}}"
    hfm_name="${HFM_NAME:-hfm_${FLOW_EPOCHS}epochs_${run_id}}"
    args=(--root_path "$ROOT_PATH" --dataset "$dataset" --shots "$SHOTS"
          --seed "$seed" --model_name "$MODEL" --backbone "$BACKBONE"
          --entail_weight "$ENTAIL_WEIGHT" --save_path "$save_path"
          --hfm_name "$hfm_name" --checkpoint_root "${OUTPUT_ROOT}/checkpoints"
          --cache_root "${OUTPUT_ROOT}/data/features" --batch_size "$BATCH_SIZE"
          --num_workers "$NUM_WORKERS" --stepsize "$STEPSIZE" --max_steps "$MAX_STEPS")
}
