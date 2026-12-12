#!/usr/bin/env bash
# Serve one model with vLLM in Halo's own image and score it with eval_worlds.py.
#
#   bash run_vllm_eval.sh <model-path-or-id> <out-prefix> [seeds] [port]
#
# The vLLM server runs in Docker (image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1)
# and eval_worlds.py talks to it over the OpenAI-compatible /v1 endpoint, which is
# the same path the judges' eval_command uses on HF Jobs.
set -euo pipefail

MODEL="${1:?model path or hub id}"
PREFIX="${2:?output prefix, e.g. results/base.s012}"
SEEDS="${3:-0,1,2}"
PORT="${4:-8000}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
SERVED="$(basename "$MODEL")"

echo "=== vLLM server: $MODEL on port $PORT ==="
docker rm -f "rb-vllm-$PORT" >/dev/null 2>&1 || true
docker run -d --name "rb-vllm-$PORT" --gpus all \
  --shm-size=8g \
  -p "${PORT}:8000" \
  -v "C:/Users/Chris4K/.cache/huggingface:/root/.cache/huggingface:ro" \
  -v "C:/Users/Chris4K/models:/models:ro" \
  "$IMAGE" \
  vllm serve "$MODEL" --port 8000 --dtype auto --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --enable-prefix-caching --served-model-name "$SERVED" \
  >/dev/null

echo "waiting for the server to answer /v1/models ..."
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "server ready after $((i * 10))s"
    break
  fi
  if [ "$i" -eq 180 ]; then
    echo "server never became ready" >&2
    docker logs "rb-vllm-$PORT" >&2 || true
    exit 1
  fi
  sleep 10
done

echo "=== eval: $MODEL, seeds $SEEDS ==="
/c/Users/Chris4K/AppData/Local/Programs/Python/Python313/python.exe "$HERE/eval_worlds.py" \
  --model "$SERVED" \
  --data Chris4K/readbook-worlds \
  --backend openai \
  --base_url "http://127.0.0.1:${PORT}/v1" \
  --seeds "$SEEDS" \
  --temperature 0.7 \
  --top_p 0.95 \
  --max_tokens 1536 \
  --concurrency 64 \
  --out "${PREFIX}.metrics.json" \
  --dump "${PREFIX}.completions.jsonl"

docker rm -f "rb-vllm-$PORT" >/dev/null 2>&1 || true
echo "=== done: ${PREFIX}.metrics.json ==="
