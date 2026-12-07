#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$scripts/train.sh" "$@"
bash "$scripts/hfm_train_wContra.sh" "$@"
bash "$scripts/test.sh" "$@"
