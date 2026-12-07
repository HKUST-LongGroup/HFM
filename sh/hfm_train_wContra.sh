#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
for seed in $SEEDS; do
    for dataset in $DATASETS; do
        configure_run
        run "$PYTHON" hfm_train_geo_consis_wContra.py "${args[@]}" --epochs "$FLOW_EPOCHS" "$@"
    done
done
