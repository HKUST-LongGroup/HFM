#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
for seed in $SEEDS; do
    for dataset in $DATASETS; do
        configure_run
        run "$PYTHON" train.py "${args[@]}" --n_iters "$N_ITERS" --max_epochs "$MAX_EPOCHS" "$@"
    done
done
