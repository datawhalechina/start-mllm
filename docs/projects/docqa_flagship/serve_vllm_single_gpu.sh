#!/usr/bin/env bash
# Linux，单张 16 GiB 显卡，Qwen3-VL Instruct。用 bash 调用，Ctrl+C 停止服务。
set -eu
model=${1:?请传入模型 ID 或本地权重目录}
shift
length=${MAX_MODEL_LEN:-6144}
batch_tokens=${MAX_BATCHED_TOKENS:-$length}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_NO_USAGE_STATS=1
# 关闭可选采样器，避免在轻量环境中额外编译 FlashInfer 算子。
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

# 多页裁剪请求同时发送两张原图和一张局部图。
exec vllm serve "$model" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --served-model-name "${MODEL_ID:-qwen3vl}" \
  --dtype bfloat16 --enforce-eager --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.76}" \
  --max-model-len "$length" --max-num-batched-tokens "$batch_tokens" --max-num-seqs 4 \
  --limit-mm-per-prompt '{"image":3,"video":0}' --mm-processor-cache-gb 0 \
  "$@" \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --generation-config vllm
