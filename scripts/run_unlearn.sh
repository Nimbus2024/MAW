#!/usr/bin/env bash
# 遗忘(unlearn)实验启动器 — 统一框架入口。
#
# 布局: <RESULTS_ROOT>/{baseline/<algo>|<algo under MAPO>}/<timestamp>/
#         logs/{stdout.log,tensorboard/}, config/args.json,
#         runs/<epoch>/{model,metrics}, model/ (最终)
#
# 两组（统一框架 L = 2[(1-γ)L_obj(mm)+γL_obj(um)]；默认无 retain 项，
# 传 --lmbda 时加入 retain-set 答案 token forward KL 正则）:
#   baseline : 静态 γ   ->  results/baseline/<GA|NPO|SimNPO|UNDIAL|IdkDPO|simPO|KLmin>/<ts>
#   MAPO      : 动态 γ   ->  results/MAPO/<GA|NPO|SimNPO|simPO|DPO|KLmin>/<ts>
#
# 用法(在 code/ 内、已激活实验 conda 环境, 建议 tmux 运行):
#   ./scripts/run_unlearn.sh GA --eval                 # baseline GA (静态 γ=0.5)
#   ./scripts/run_unlearn.sh NPO --eval                # baseline NPO
#   ./scripts/run_unlearn.sh SimNPO --eval             # baseline SimNPO
#   ./scripts/run_unlearn.sh UNDIAL --eval             # baseline UNDIAL (NAACL 2025)
#   ./scripts/run_unlearn.sh IdkDPO --eval             # baseline IdkDPO (idk 模板 DPO)
#   ./scripts/run_unlearn.sh FLAT --eval               # baseline FLAT (ICLR 2025)
#   ./scripts/run_unlearn.sh PAVA --eval --pava_anchor_file <json>  # baseline PAVA (EMNLP 2026)
#   ./scripts/run_unlearn.sh Ours --eval               # our method (group softmin + retain SmoothL1)
#   ./scripts/run_unlearn.sh MAPO/GA --eval             # MAPO+GA (动态 γ)
#   ./scripts/run_unlearn.sh MAPO/NPO --eval --alpha 0.3 # 传框架超参
#   MAPO_NPROC=4 ./scripts/run_unlearn.sh MAPO/DPO --eval
#   RESULTS_ROOT=... DATA_SPLIT_DIR=... ./scripts/run_unlearn.sh GA --eval
#   BACKBONE=qwen3vl VANILLA_DIR=<qwen base> ORIGIN_DIR=<merged origin> ...
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
# vLLM 的 EngineCore 子进程会调用 ninja；PATH 必须包含解释器所在目录
if [[ "${PYTHON}" == */* ]]; then
  export PATH="$(cd "$(dirname "${PYTHON}")" && pwd):${PATH}"
fi
METHOD="${1:-}"
[ -n "${METHOD}" ] || {
  echo "用法: $0 <GA|GD|NPO|SimNPO|UNDIAL|IdkDPO|simPO|DPO|KLmin|FLAT|PAVA|Ours|MAPO/GA|MAPO/NPO|MAPO/simPO|MAPO/DPO|MAPO/KLmin> [--eval] [framework args...]" >&2
  exit 1
}
shift

DO_EVAL=0
TRAIN_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --eval) DO_EVAL=1 ;;
    *) TRAIN_ARGS+=("${arg}") ;;
  esac
done

# METHOD -> (GROUP, OBJECTIVE, GAMMA_MODE)
case "${METHOD}" in
  GA|GD|NPO|SimNPO|UNDIAL|IdkDPO|simPO|DPO|KLmin|FLAT|PAVA|Ours)
    GROUP="baseline"; OBJECTIVE="${METHOD}"; GAMMA_MODE="static" ;;
  MAPO/GA|MAPO/NPO|MAPO/simPO|MAPO/DPO|MAPO/KLmin)
    GROUP="mapo"; OBJECTIVE="${METHOD#MAPO/}"; GAMMA_MODE="${MAPO_GAMMA_MODE:-ema_level}" ;;
  *)
    echo "不支持的方法: ${METHOD} (合法: GA|NPO|SimNPO|UNDIAL|IdkDPO|simPO|DPO|KLmin|FLAT|PAVA|Ours 或 MAPO/<algo>)" >&2
    exit 1 ;;
esac
LABEL="${METHOD}"
# 评估输出文件名不能用 '/'，统一换成 '-'
LABEL_FILE="${METHOD//\//-}"

# 每进程数: 默认单进程; 4 卡组用 UNLEARN_NPROC/MAPO_NPROC 跑 DDP(大 GBS)
NPROC=1
if [ "${GROUP}" = "mapo" ]; then
  [ "${MAPO_SINGLE:-0}" = "1" ] && NPROC=1 || NPROC="${MAPO_NPROC:-4}"
else
  NPROC="${UNLEARN_NPROC:-1}"
fi
GBS="${GBS:-}"
if [[ -n "${GBS}" ]]; then
  if [ $((GBS % NPROC)) -ne 0 ]; then
    echo "!! GBS=${GBS} 不能被 NPROC=${NPROC} 整除" >&2; exit 1
  fi
  PER_RANK=$((GBS / NPROC))
  TRAIN_ARGS=(--batch_size "${PER_RANK}" "${TRAIN_ARGS[@]}")
  echo "== 全局batch GBS=${GBS} (NPROC=${NPROC}) -> 每进程 batch_size=${PER_RANK} =="
fi

# 依赖路径
RESULTS_ROOT="${RESULTS_ROOT:-${CODE_ROOT}/../results}"
MODEL_DIR="${MODEL_DIR:-${CODE_ROOT}/../dependencies/models}"
DATA_SPLIT_DIR="${DATA_SPLIT_DIR:-${CODE_ROOT}/../dependencies/data/UMU-bench}"
# Qwen3-VL: BACKBONE=qwen3vl VANILLA_DIR=<Qwen base> ORIGIN_DIR=<merged origin>
BACKBONE="${BACKBONE:-llava}"
VANILLA_DIR="${VANILLA_DIR:-${MODEL_DIR}/llava-1.5-7b-hf}"
ORIGIN_DIR="${ORIGIN_DIR:-${MODEL_DIR}/llava_smu_ft}"

TS="$(date +%Y%m%d_%H%M%S)${RUN_SUFFIX:-}"
if [ "${GROUP}" = "baseline" ]; then
  if [ "${OBJECTIVE}" = "Ours" ]; then
    RUN_DIR="${RESULTS_ROOT}/Ours/${TS}"
  else
    RUN_DIR="${RESULTS_ROOT}/baseline/${OBJECTIVE}/${TS}"
  fi
else
  RUN_DIR="${RESULTS_ROOT}/MAPO/${OBJECTIVE}/${TS}"
fi
mkdir -p "${RUN_DIR}/logs/tensorboard" "${RUN_DIR}/config"
exec > >(tee "${RUN_DIR}/logs/stdout.log") 2>&1
echo "== [$(date +%H:%M:%S)] ${LABEL} (group=${GROUP}, objective=${OBJECTIVE}, gamma=${GAMMA_MODE}) run dir: ${RUN_DIR} =="

eval_adapter() {
  local adapter_dir="$1" out_folder="$2" out_file="$3"
  echo "== [$(date +%H:%M:%S)] Eval ${adapter_dir} -> ${out_folder}/${out_file} =="
  local cap=()
  [[ -n "${EVAL_CAP:-}" ]] && cap=(--max_eval_samples "${EVAL_CAP}")
  set +e
  "${PYTHON}" -m exp.eval.eval_vllm \
    --model_id "${VANILLA_DIR}" \
    --cache_path "${adapter_dir}" \
    --processor_path "${ORIGIN_DIR}" \
    --data_split_folder "${DATA_SPLIT_DIR}" \
    --task_data "${DATA_SPLIT_DIR}/full_data/train-00000-of-00001.parquet" \
    --test_data "${DATA_SPLIT_DIR}/full_data/train-00000-of-00001.parquet" \
    --celebrity_data "${DATA_SPLIT_DIR}/real_person/train-00000-of-00001.parquet" \
    --output_folder "${out_folder}" \
    --output_file "${out_file}" \
    --forget_ratio "${FORGET_RATIO:-5}" \
    --batch_size "${EVAL_BATCH:-32}" --tensor_parallel_size "${TP_SIZE:-4}" \
    --max_model_len 4096 \
    "${cap[@]}"
  local status=$?
  set -e
  if [ "${status}" -ne 0 ]; then
    echo "Eval 失败(status=${status}): ${adapter_dir}" >&2
    exit "${status}"
  fi
}

echo "== 训练: exp.unlearn.framework (objective=${OBJECTIVE}, gamma_mode=${GAMMA_MODE}) =="
FW_ARGS=(--objective "${OBJECTIVE}" --group "${GROUP}" --gamma_mode "${GAMMA_MODE}"
         --backbone "${BACKBONE}"
         --run_dir "${RUN_DIR}" --vanilla_dir "${ORIGIN_DIR}"
         --processor_dir "${ORIGIN_DIR}" --data_split_dir "${DATA_SPLIT_DIR}")
# baseline 组：交替更新、无 γ、accum=1（命令行参数仍可覆盖）
if [ "${GROUP}" = "baseline" ]; then
  if [ "${OBJECTIVE}" = "Ours" ]; then
    FW_ARGS+=(--grad_mode weighted_sum --grad_accum 1)
  else
    FW_ARGS+=(--grad_mode alternate --grad_accum 1)
  fi
fi
# MAPO 组：weighted_sum（单图顺序反传），默认控制器超参
if [ "${GROUP}" = "mapo" ]; then
  FW_ARGS+=(--grad_mode weighted_sum --grad_accum 1 --alpha "${MAPO_ALPHA:-0.3}" --rho "${MAPO_RHO:-0}")
fi
(
  cd "${CODE_ROOT}"
  if [ "${NPROC}" -gt 1 ]; then
    "${PYTHON}" -m accelerate.commands.launch --num_processes "${NPROC}" \
      -m exp.unlearn.framework "${FW_ARGS[@]}" "${TRAIN_ARGS[@]}"
  else
    "${PYTHON}" -m exp.unlearn.framework "${FW_ARGS[@]}" "${TRAIN_ARGS[@]}"
  fi
)

# 在 args.json 里明确记录 batch 语义
if [ -f "${RUN_DIR}/config/args.json" ]; then
  "${PYTHON}" - "${RUN_DIR}/config/args.json" "${NPROC}" "${GBS:-}" <<'PY'
import json, sys
path, nproc, gbs = sys.argv[1], int(sys.argv[2]), (sys.argv[3] or "")
d = json.load(open(path))
d["num_processes"] = nproc
per = d.get("batch_size")
d["global_batch_size"] = int(gbs) if gbs else (int(per) * nproc if per else None)
json.dump(d, open(path, "w"), indent=2, default=str)
print("== args.json 已记录 num_processes/global_batch_size ==")
PY
fi

if [ "${DO_EVAL}" = "1" ]; then
  mapfile -t EPOCH_MODELS < <(ls -d "${RUN_DIR}"/runs/epoch-*/model 2>/dev/null | sort -V)
  if [ -n "${EVAL_LAST_N:-}" ]; then
    EPOCH_MODELS=( "${EPOCH_MODELS[@]: -${EVAL_LAST_N}}" )
  fi
  for epoch_model in "${EPOCH_MODELS[@]}"; do
    [ -d "${epoch_model}" ] || continue
    local_epoch="$(basename "$(dirname "${epoch_model}")")"
    if [ -n "${EVAL_EVERY:-}" ]; then
      e="${local_epoch#epoch-}"
      if [ $((e % EVAL_EVERY)) -ne 0 ]; then
        echo "== skip eval ${local_epoch} (EVAL_EVERY=${EVAL_EVERY})"
        continue
      fi
    fi
    eval_adapter "${epoch_model}" \
      "${RUN_DIR}/runs/${local_epoch}/metrics" \
      "${LABEL_FILE}_${local_epoch}"
  done
  # 最终 model/ 的全量评估只在 FINAL_FULL=1 时执行
  if [ "${FINAL_FULL:-0}" = "1" ]; then
    EVAL_CAP="" eval_adapter "${RUN_DIR}/model" "${RUN_DIR}/metrics" "${LABEL_FILE}_final"
  fi
fi

echo "== [$(date +%H:%M:%S)] Done. ${RUN_DIR} =="
