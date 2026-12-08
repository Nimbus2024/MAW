#!/usr/bin/env bash
# Per-sample likelihood export. Example:
#   ./scripts/run_likelihood.sh --base ../dependencies/models/llava_smu_ft \
#     --split forget_5 --limit 20 --output ../results/_analysis/lik/forget5.jsonl
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
cd "${CODE_ROOT}"
exec "${PYTHON}" -m exp.eval.likelihood "$@"
