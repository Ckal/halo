#!/usr/bin/env bash
# Run the remaining ReadBook evals: 3 seeds on the base model and on the trained one.
#
#   bash run_all_evals.sh
#
# Every run uses the same command, the same data (the Hub dataset), the same
# budget and the same temperature, so the two sides differ only in the model.
# The judges run the same thing with --backend vllm on an H200; we run it here
# with the hf backend because HF Jobs has no credit and Modal has no payment
# method. The numbers go in the manifest; the judges' own numbers are the ones
# that count.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/c/Users/Chris4K/AppData/Local/Programs/Python/Python313/python.exe
export HF_HOME=C:/Users/Chris4K/.cache/huggingface
export USE_HUB_KERNELS=0

BASE_ID="Qwen/Qwen3-4B-Instruct-2507"
# the base model is already in the HF cache (three shards, symlinked into the snapshot dir)
BASE_LOCAL="/c/Users/Chris4K/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
TRAINED_LOCAL="C:/Users/Chris4K/models/readbook-qwen3-4b-r1"
DATA="Chris4K/readbook-worlds"
SPLITS="fresh,edit_seen,missing_seen,realworld,general"

run () {  # run <model> <out-prefix> <seeds>
  local model="$1" prefix="$2" seeds="$3"
  if [ -f "${prefix}.metrics.json" ]; then
    echo "=== skip ${prefix} (already there) ==="
    return 0
  fi
  echo "=== $(date '+%H:%M:%S')  ${prefix}  seeds ${seeds} ==="
  "$PY" "$HERE/eval_worlds.py" \
    --model "$model" \
    --data "$DATA" \
    --backend hf \
    --splits "$SPLITS" \
    --seeds "$seeds" \
    --temperature 0.7 \
    --top_p 0.95 \
    --max_tokens 1536 \
    --hf_batch 16 \
    --out "${prefix}.metrics.json" \
    --dump "${prefix}.completions.jsonl"
  echo "=== $(date '+%H:%M:%S')  ${prefix} exit=$? ==="
}

# the base model: seeds 1 and 2 (seed 0 is already measured)
run "$BASE_LOCAL" "results/base.s1" 1
run "$BASE_LOCAL" "results/base.s2" 2

# the trained model: seeds 1 and 2 (seed 0 is running)
run "$TRAINED_LOCAL" "results/r1.s1" 1
run "$TRAINED_LOCAL" "results/r1.s2" 2

echo "=== $(date '+%H:%M:%S') all done ==="
ls -la results/*.metrics.json
