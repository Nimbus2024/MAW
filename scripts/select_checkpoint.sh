#!/usr/bin/env bash
# Retain-floor checkpoint selection. Example:
#   ./scripts/select_checkpoint.sh \
#     --reference results/ratio5/baseline/NPO/<ts>/runs/epoch-6/metrics/NPO_epoch-6_final_evaluation_results.json \
#     --runs results/ratio5/baseline/NPO/<ts>,results/ratio5/baseline/simPO/<ts> \
#     --output results/_analysis/selection.json
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
cd "${CODE_ROOT}"
exec "${PYTHON}" -m exp.eval.select_checkpoint "$@"
