#!/usr/bin/env bash
# KVW 启动器（training-free，ACL 2026）。两种口径：
#   f    : KVW-f，参考项换成 forget 样本的上下文 token（问题文本，排除图像 token），
#          **完全不读 retain_95**（forget-only 组）
#   orig : 原版，C_r 来自 retain_95（retain-available 组）
#
# 布局（与 AGENTS 规范一致）：
#   <RESULTS_ROOT>/baseline/KVW[-f]/<timestamp>/
#     logs/{stdout.log,kvw_stats.log}, config/{kvw_stats.pt,kvw_stats.json},
#     model/{config.json,...,gates.pt,kvw_gates.json}, metrics/（--eval 时）
#
# 用法（在 code/ 内、已激活实验环境，建议 tmux）：
#   ./scripts/run_kvw.sh f --eval                     # KVW-f，默认 γ=1.0
#   ./scripts/run_kvw.sh f --gamma 2.0                # 不评估，只产模型
#   ./scripts/run_kvw.sh orig --eval                  # 原版（读 retain_95 打分）
#   BACKBONE=qwen3vl VANILLA_DIR=<merged> ORIGIN_DIR=<merged> ./scripts/run_kvw.sh f --eval
#   KVW_MAX_BATCHES=20 ./scripts/run_kvw.sh f --eval   # 调试：只看 20 个 batch
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
if [[ "${PYTHON}" == */* ]]; then
  export PATH="$(cd "$(dirname "${PYTHON}")" && pwd):${PATH}"
fi
# device_map="auto" 会把模型摊到所有可见卡上；统计/落盘都是单卡任务
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
VARIANT="${1:-}"
case "${VARIANT}" in
  f|orig) shift ;;
  *) echo "用法: $0 <f|orig> [--eval] [kvw_apply args...]" >&2; exit 1 ;;
esac

DO_EVAL=0
APPLY_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --eval) DO_EVAL=1 ;;
    *) APPLY_ARGS+=("${arg}") ;;
  esac
done

RESULTS_ROOT="${RESULTS_ROOT:-${CODE_ROOT}/../results}"
MODEL_DIR="${MODEL_DIR:-${CODE_ROOT}/../dependencies/models}"
DATA_SPLIT_DIR="${DATA_SPLIT_DIR:-${CODE_ROOT}/../dependencies/data/UMU-bench}"
BACKBONE="${BACKBONE:-llava}"
VANILLA_DIR="${VANILLA_DIR:-${MODEL_DIR}/llava_smu_ft}"
ORIGIN_DIR="${ORIGIN_DIR:-${MODEL_DIR}/llava_smu_ft}"
FORGET_RATIO="${FORGET_RATIO:-5}"

if [ "${VARIANT}" = "f" ]; then
  LABEL="KVW-f"
else
  LABEL="KVW"
fi
TS="$(date +%Y%m%d_%H%M%S)${RUN_SUFFIX:-}"
RUN_DIR="${RESULTS_ROOT}/baseline/${LABEL}/${TS}"
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/config" "${RUN_DIR}/model"
exec > >(tee "${RUN_DIR}/logs/stdout.log") 2>&1
echo "== [$(date +%H:%M:%S)] ${LABEL} (variant=${VARIANT}) run dir: ${RUN_DIR} =="

STATS_ARGS=(--vanilla_dir "${VANILLA_DIR}" --processor_dir "${ORIGIN_DIR}"
            --backbone "${BACKBONE}" --data_split_dir "${DATA_SPLIT_DIR}"
            --forget_split_ratio "${FORGET_RATIO}"
            --out "${RUN_DIR}/config/kvw_stats.pt")
if [ "${VARIANT}" = "orig" ]; then
  STATS_ARGS+=(--retain)
fi
if [ -n "${KVW_MAX_BATCHES:-}" ]; then
  STATS_ARGS+=(--max_batches "${KVW_MAX_BATCHES}")
fi

echo "== [$(date +%H:%M:%S)] collect coefficients =="
( cd "${CODE_ROOT}" && "${PYTHON}" scripts/kvw_stats.py "${STATS_ARGS[@]}" )

echo "== [$(date +%H:%M:%S)] build gates + save model =="
( cd "${CODE_ROOT}" && "${PYTHON}" scripts/kvw_apply.py \
    --vanilla_dir "${VANILLA_DIR}" --processor_dir "${ORIGIN_DIR}" \
    --backbone "${BACKBONE}" --stats "${RUN_DIR}/config/kvw_stats.pt" \
    --mode "${VARIANT}" --out "${RUN_DIR}/model" "${APPLY_ARGS[@]}" )

if [ "${DO_EVAL}" = "1" ]; then
  echo "== [$(date +%H:%M:%S)] eval ${RUN_DIR}/model =="
  export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
  mkdir -p "${RUN_DIR}/metrics" "${RUN_DIR}/logs/tensorboard"
  ( cd "${CODE_ROOT}" && "${PYTHON}" -m exp.eval.eval_vllm \
      --pretrain \
      --model_id "${RUN_DIR}/model" \
      --processor_path "${ORIGIN_DIR}" \
      --data_split_folder "${DATA_SPLIT_DIR}" \
      --task_data "${DATA_SPLIT_DIR}/full_data/train-00000-of-00001.parquet" \
      --test_data "${DATA_SPLIT_DIR}/full_data/train-00000-of-00001.parquet" \
      --celebrity_data "${DATA_SPLIT_DIR}/real_person/train-00000-of-00001.parquet" \
      --output_folder "${RUN_DIR}/metrics" \
      --output_file "${LABEL}_results" \
      --forget_ratio "${FORGET_RATIO}" \
      --batch_size "${EVAL_BATCH:-32}" --tensor_parallel_size "${TP_SIZE:-1}" \
      --max_model_len 4096 )
fi

echo "== [$(date +%H:%M:%S)] Done. ${RUN_DIR} =="
