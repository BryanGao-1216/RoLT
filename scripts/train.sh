#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Downloads and packs the data, trains one benchmark's model (forced start from step 0), then its DFlash draft, on all
# visible GPUs. The global batches of the paper's runs are kept whatever the GPU count.
#   bash scripts/train.sh <libero|robotwin|gr1> [model config overrides, e.g. --max_steps 10]
# Multi-node: set NNODES, NODE_RANK, MASTER_ADDR (and MASTER_PORT) on every node.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: $0 <libero|robotwin|gr1> [overrides]}
shift
ENVS=${ENVS:-envs}
if [ -n "${PY:-}" ]; then
  :
elif [ -x "$ENVS/train/bin/python" ]; then
  PY=$ENVS/train/bin/python
else
  PY=$(command -v python)
fi
HF=${HF:-$ENVS/train/bin/hf}
NNODES=${NNODES:-1}
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
GPU_GB=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory >> 30)")

case $B in
  libero) SCRIPT=train_libero.py BATCH=384 CAP=24 DRAFT_STEPS=6000 DRAFT_BATCH=64 ;;
  robotwin) SCRIPT=train_robots.py BATCH=64 CAP=8 DRAFT_STEPS=4000 DRAFT_BATCH=32 ;;
  gr1) SCRIPT=train_robots.py BATCH=256 CAP=16 DRAFT_STEPS=4000 DRAFT_BATCH=32 ;;
  *) echo "unknown benchmark: $B" >&2; exit 1 ;;
esac

CFG=configs/$B.yaml
OUT=$(awk '/^output_dir:/ {print $2}' "$CFG")
OUT=${OUT:-outputs/$B}
MODEL_ID=$(awk '/^model_id:/ {print $2}' "$CFG")
DATA_ROOT=$(awk '/^root:/ {print $2}' "$CFG")

download() {  # <model|dataset> <repo> <dir> [hf download args...]
  [ -f "$3/.complete" ] && return
  $HF download "$2" --repo-type "$1" --local-dir "$3" "${@:4}"
  touch "$3/.complete"
}
case $B in
  libero)
    if [ -n "$DATA_ROOT" ] && [ -d "$DATA_ROOT" ]; then
      echo "using local LIBERO dataset: $DATA_ROOT"
    else
      download dataset physical-intelligence/libero data/libero
    fi
    ;;
  robotwin)
    download dataset StarVLA/RoboTwin-Randomized data/robotwin --include "Clean/*" "Randomized/*"
    [ -f data/robotwin_pack/meta.json ] ||
      $PY scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack ;;
  gr1)
    download dataset nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim data/gr1 --include "gr1_unified.*"
    [ -f data/gr1_pack/meta.json ] || $PY scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack ;;
esac

WORLD=$((NGPU * NNODES))
for b in "$BATCH" "$DRAFT_BATCH"; do
  if [ $((b % WORLD)) -ne 0 ]; then echo "global batch $b is not divisible by $WORLD GPUs" >&2; exit 1; fi
done
run() {
  $PY -m torch.distributed.run --nnodes "$NNODES" --nproc-per-node "$NGPU" --node-rank "${NODE_RANK:-0}" \
    --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port "${MASTER_PORT:-29500}" "$@"
}

if [ -f "$OUT/final/dataset_stats.json" ]; then
  echo "$OUT/final exists"
else
  PER=$(awk '/^per_device_train_batch_size:/ {print $2}' "$CFG")
  if [ "$GPU_GB" -lt 100 ] && [ "$PER" -gt "$CAP" ]; then PER=$CAP; fi
  while [ $((BATCH % (PER * WORLD))) -ne 0 ]; do PER=$((PER - 1)); done
  run "scripts/$SCRIPT" --config "$CFG" --output_dir "$OUT" \
    --per_device_train_batch_size "$PER" --gradient_accumulation_steps $((BATCH / (PER * WORLD))) "$@"
fi

if [ "${SKIP_DFLASH:-0}" = "1" ]; then echo "SKIP_DFLASH=1, skipping DFlash"; exit 0; fi
if [ -f "${OUT}_dflash/.complete" ]; then echo "${OUT}_dflash exists"; exit 0; fi
if [[ "$MODEL_ID" == *"Qwen3.5-4B"* ]]; then
  download model z-lab/Qwen3.5-4B-DFlash checkpoints/Qwen3.5-4B-DFlash
  DFLASH_INIT=(--init_draft checkpoints/Qwen3.5-4B-DFlash)
elif [ "${RUN_DFLASH:-0}" = "1" ]; then
  DFLASH_INIT=()
else
  echo "non-4B backbone ($MODEL_ID): skipping DFlash draft (set RUN_DFLASH=1 to train from scratch)"
  exit 0
fi
run scripts/train_dflash.py --config "$CFG" --ckpt "$OUT/final" --out "${OUT}_dflash" \
  "${DFLASH_INIT[@]}" --steps "$DRAFT_STEPS" --batch $((DRAFT_BATCH / WORLD)) --lr 3e-4
touch "${OUT}_dflash/.complete"
