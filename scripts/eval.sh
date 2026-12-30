#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Evaluates a checkpoint on the full protocol of one benchmark in real time (the simulator never pauses for the model):
# plan-ahead with forced start, DFlash speculative decoding when a draft is given, one plan server and one simulator
# per GPU.
#   bash scripts/eval.sh <libero|robotwin|gr1> [checkpoint] [dflash draft] [evaluator args...]
# Defaults: outputs/<benchmark>/final and, if present, its draft outputs/<benchmark>_dflash (both from train.sh).
# TASKS (colon-separated) restricts RoboTwin / GR-1 to a subset.
# If the vLLM server fails with `cuda_runtime.h: No such file or directory`, set VLLM_USE_FLASHINFER_SAMPLER=0 (greedy
# decoding is unaffected); with `undefined symbol: cublasGemmEx`, preload the pip cuBLAS libraries:
#   LD_PRELOAD=envs/serve/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13:<same dir>/libcublasLt.so.13
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: $0 <libero|libero_plus|robotwin|gr1> [checkpoint] [dflash draft] [evaluator args...]}
if [ "$B" = "libero-plus" ]; then B=libero_plus; fi
ENVS=$(realpath -m "${ENVS:-envs}")
TP=$(realpath -m "${THIRD_PARTY:-third_party}")
CONDA_BASE=${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
LIBERO_PLUS_ROOT=${LIBERO_PLUS_ROOT:-/home/gaowenbin/workspace/benchmarks/LIBERO-plus}

if [ -z "${SERVE:-}" ]; then
  if [ -x "$ENVS/serve/bin/python" ]; then
    SERVE=$ENVS/serve/bin/python
  elif [ -x "$CONDA_BASE/envs/vllm/bin/python" ]; then
    SERVE=$CONDA_BASE/envs/vllm/bin/python
  else
    SERVE=$(command -v python)
  fi
fi

if [ -z "${SIM:-}" ]; then
  if [ -x "$ENVS/$B/bin/python" ]; then
    SIM=$ENVS/$B/bin/python
  elif [ "$B" = libero_plus ] && [ -x "$CONDA_BASE/envs/libero-pro/bin/python" ]; then
    SIM=$CONDA_BASE/envs/libero-pro/bin/python
  elif [ "$B" = libero ] && [ -x "$CONDA_BASE/envs/work/bin/python" ]; then
    SIM=$CONDA_BASE/envs/work/bin/python
  else
    SIM=$(command -v python)
  fi
fi

[ -x "$SERVE" ] || { echo "SERVE python not found: $SERVE" >&2; exit 1; }
[ -x "$SIM" ] || { echo "SIM python not found: $SIM" >&2; exit 1; }

case $B in
  libero | libero_plus) K=${PLAN_AHEAD:-3} ;;
  robotwin) K=${PLAN_AHEAD:-3} ;;
  gr1) K=${PLAN_AHEAD:-7} ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac

if [ $# -ge 2 ] && [[ $2 != --* ]]; then
  CKPT=$(realpath "$2")
  shift 2
else
  if { [ "$B" = libero ] || [ "$B" = libero_plus ]; } && [ -f "/home/gaowenbin/workspace/trained_models/libero_qwen35_0.8b/final/dataset_stats.json" ]; then
    CKPT="/home/gaowenbin/workspace/trained_models/libero_qwen35_0.8b/final"
  elif { [ "$B" = libero ] || [ "$B" = libero_plus ]; } && [ -f "outputs/libero_qwen35_0.8b/final/dataset_stats.json" ]; then
    CKPT=$(realpath "outputs/libero_qwen35_0.8b/final")
  else
    CKPT=$(realpath "outputs/$B/final")
  fi
  shift 1
fi

DRAFT=()
if [ $# -gt 0 ] && [[ $1 != --* ]]; then
  DRAFT=(--draft "$(realpath "$1")")
  shift
elif [ -f "outputs/${B}_dflash/model.safetensors" ]; then
  DRAFT=(--draft "$(realpath "outputs/${B}_dflash")")
else
  echo "no DFlash draft given: running without speculative decoding" >&2
fi
OUT=${OUT:-outputs/eval/$B}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
mkdir -p "$OUT"

if [ "$B" = libero ] || [ "$B" = libero_plus ]; then
  # RoLT uses greedy decoding (temperature=0); avoid FlashInfer sampling JIT failures on GCC > 12 / missing headers.
  export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}
  LIBERO_FLAGS=(--plan_ahead "$K" --gpu_mem "${GPU_MEM:-0.4}")
  if [ "$B" = libero_plus ]; then
    [ -d "$LIBERO_PLUS_ROOT/libero/libero" ] || { echo "LIBERO-plus repo not found: $LIBERO_PLUS_ROOT" >&2; exit 1; }
    if [ ! -d "$LIBERO_PLUS_ROOT/libero/libero/assets/scenes" ]; then
      echo "ERROR: $LIBERO_PLUS_ROOT/libero/libero/assets/scenes is missing." >&2
      echo "Download assets.zip from https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main and extract its assets/ contents into $LIBERO_PLUS_ROOT/libero/libero/assets/" >&2
      exit 1
    fi
    export LIBERO_PLUS_ROOT
    export LIBERO_BENCHMARK_ROOT="$LIBERO_PLUS_ROOT/libero/libero"
    export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-/tmp/libero_plus_config}
    export PYTHONPATH="$LIBERO_PLUS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    # Official LIBERO-plus evaluation uses 1 trial per task across all 10,030 perturbed tasks.
    LIBERO_FLAGS+=(--max_episodes_per_task "${MAX_EPISODES_PER_TASK:-1}")
  fi
  echo "${B^^} eval: ckpt=$CKPT sim=$SIM serve=$SERVE gpus=${GPUS[*]} out=$OUT"
  # Ensure LIBERO config exists and verify simulator imports before spawning parallel ranks.
  echo N | "$SIM" -c "import sys; sys.path.insert(0, '.'); from rolt.libero.evaluator import _ensure_libero_config; _ensure_libero_config(); import libero.libero.envs.env_wrapper" >/dev/null || {
    echo "ERROR: Failed to import LIBERO/robosuite in $SIM. If you see a NumPy 2 ABI error, run: pip install 'numpy==1.26.4' in that env." >&2
    exit 1
  }
  if [ "$K" -gt 0 ]; then LIBERO_FLAGS+=(--plan_ahead_prefix); fi
  if [ "${REALTIME:-1}" = "1" ]; then LIBERO_FLAGS+=(--realtime); fi
  EVALS=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}") RANK=$i LOCAL_RANK=$i WORLD_SIZE=${#GPUS[@]} \
      "$SIM" scripts/eval_libero.py --model "$CKPT" --server_python "$SERVE" \
      "${LIBERO_FLAGS[@]}" "${DRAFT[@]}" --log_dir "$OUT" "$@" > "$OUT/eval_rank$i.log" 2>&1 &
    EVALS+=($!)
  done
  wait "${EVALS[@]}"
  "$SIM" -c "import json, sys; sys.path[:0] = ['scripts']; from eval_libero import summarize; \
s = summarize('$OUT', ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']); \
json.dump(s, open('$OUT/summary.json', 'w'), indent=2); \
[print(f'  {k}: {100*v[\"success_rate\"]:.2f}% ({v[\"success\"]}/{v[\"total\"]})') for k, v in s['suites'].items()]; \
[print(f'  [{k}]: {100*v[\"success_rate\"]:.2f}% ({v[\"success\"]}/{v[\"total\"]})') for k, v in s.get('categories', {}).items()]; \
o = s['overall']; \
print(f'${B^^} overall (suite avg): {100*o[\"success_rate\"]:.2f}% ({o[\"success\"]}/{o[\"total\"]})' if o['success_rate'] is not None else '${B^^} overall: N/A'); \
m = s.get('overall_micro'); \
m and m['success_rate'] is not None and print(f'${B^^} total (task avg): {100*m[\"success_rate\"]:.2f}% ({m[\"success\"]}/{m[\"total\"]})'); \
c = s.get('control_rate'); \
c and print(f'control rate: {c[\"hz_mean_over_episodes\"]} Hz (mean over episodes), {c[\"hold_steps\"]} hold / {c[\"motion_steps\"]} motion steps')"
  exit
fi

PIDS=()
SERVE_ARGS=(--realtime --encoder_graphs "${DRAFT[@]}")
if [ "$B" = robotwin ]; then SERVE_ARGS+=(--max_batch 1); else SERVE_ARGS+=(--prune_lm_head); fi
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
for g in "${GPUS[@]}"; do
  rm -f "/tmp/rolt_${B}_$$_$g.sock"*
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" "$SERVE" scripts/serve_robots.py --ckpt "$CKPT" \
    --socket "/tmp/rolt_${B}_$$_$g.sock" "${SERVE_ARGS[@]}" > "$OUT/server_$g.log" 2>&1 &
  PIDS+=($!)
done
for i in "${!GPUS[@]}"; do
  until [ -f "/tmp/rolt_${B}_$$_${GPUS[i]}.sock.ready" ]; do
    kill -0 "${PIDS[i]}" 2>/dev/null || { tail "$OUT/server_${GPUS[i]}.log"; exit 1; }
    sleep 5
  done
done

ALL=${TASKS:-$($SIM -c "import sys; sys.path[:0] = ['scripts']; from eval_$B import TASKS; print(':'.join(TASKS))")}
IFS=: read -ra ALL_TASKS <<< "$ALL"
shard() {  # <gpu index> -> the tasks of that GPU
  local i sel=()
  for ((i = $1; i < ${#ALL_TASKS[@]}; i += ${#GPUS[@]})); do sel+=("${ALL_TASKS[i]}"); done
  (IFS=:; echo "${sel[*]}")
}
run() {  # <out dir> [evaluator args...]: one evaluator per GPU, then a pass over all tasks that writes the summary
  local out=$1 i evals=()
  shift
  for i in "${!GPUS[@]}"; do
    [ -n "$(shard "$i")" ] || continue
    CUDA_VISIBLE_DEVICES=${GPUS[i]} $SIM "scripts/eval_$B.py" --socket "/tmp/rolt_${B}_$$_${GPUS[i]}.sock" \
      --out_dir "$out" --tasks "$(shard "$i")" "$@" > "$out.gpu${GPUS[i]}.log" 2>&1 &
    evals+=($!)
  done
  wait "${evals[@]}" || true
  $SIM "scripts/eval_$B.py" --socket "/tmp/rolt_${B}_$$_${GPUS[0]}.sock" --out_dir "$out" --tasks "$ALL" "$@"
}

EVAL_ARGS=(--plan_ahead "$K" --forced_start --realtime --prefetch_history)
if [ "$B" = robotwin ]; then
  export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$TP/RoboTwin}
  if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/nvidia_icd*.json 2>/dev/null | head -1) && export VK_ICD_FILENAMES
  fi
  run "$OUT" "${EVAL_ARGS[@]}" --concurrency 1 "$@"
else
  export STARVLA_ROOT=${STARVLA_ROOT:-$TP/starVLA}
  run "$OUT" "${EVAL_ARGS[@]}" --n_exec $((16 - K)) --num_workers 1 "$@"
  $SIM -c "import json; s = json.load(open('$OUT/summary.json')); \
print('GR-1 success rate:', s['success_rate'], 'control rate (Hz):', s['control_rate']['hz'])"
fi
