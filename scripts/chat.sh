#!/usr/bin/env bash
# Deploy a fine-tuned (or base) Qwen3.5 model with vLLM and launch the Web Chat UI.
#
# Usage:
#   bash scripts/chat.sh                              # default fine-tuned LIBERO Qwen3.5-0.8B
#   bash scripts/chat.sh /path/to/checkpoint          # custom checkpoint
#   bash scripts/chat.sh --base                       # base Qwen3.5-0.8B for comparison
#   CUDA_VISIBLE_DEVICES=0 bash scripts/chat.sh --enforce-eager --ui-port 7860
set -euo pipefail
cd "$(dirname "$0")/.."

DEFAULT_FT="/home/gaowenbin/workspace/trained_models/libero_qwen35_0.8b/final"
DEFAULT_BASE="/home/gaowenbin/workspace/base_models/Qwen3.5-0.8B"

EXTRA_ARGS=()
if [ $# -ge 1 ] && [ "$1" = "--base" ]; then
  EXTRA_ARGS=(--model "$DEFAULT_BASE")
  shift
elif [ $# -ge 1 ] && [[ "$1" != --* ]]; then
  EXTRA_ARGS=(--model "$1")
  shift
else
  EXTRA_ARGS=(--model "$DEFAULT_FT")
fi

export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
exec python3 scripts/chat_vllm.py "${EXTRA_ARGS[@]}" "$@"
