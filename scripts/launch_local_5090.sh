#!/usr/bin/env bash
# Local Halo training on the RTX 5090 (development only — not a submission measurement).
#
# Why plain docker and not `whitehalo`: whitehalo resolves the Docker daemon through the Docker
# context, which on Windows is npipe:////./pipe/docker_engine. whitehalo accepts only
# unix://, tcp://, http:// and https:// host URIs, so `whitehalo doctor` / `whitehalo setup` fail
# here with "Unsupported container host URI". This script uses the documented `docker run` directly.
#
# Why this hardware is dev-only: run.hardware in competition/submission.yaml accepts only
# H100 | H200 | B200 | B300 | RTX 6000 PRO. The 5090 is not a reportable measurement target.
# Use Modal (see train_halo_modal.py) for the numbers that go into the submission.
#
# Usage:
#   bash scripts/launch_local_5090.sh examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml
#
set -euo pipefail

CONFIG="${1:-examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# The scratch root: caches, temp and Halo's own scratch live off the root FS.
# On Windows this must be a Windows path Docker can bind-mount.
DATA_ROOT="${HALO_DATA_ROOT:-C:/halo-data}"
mkdir -p "$DATA_ROOT"/{hf/datasets,tmp,checkpoints}

# Halo picks FA4 automatically on Blackwell. FA4 does NOT run on compute capability 12.x
# (RTX 50-series), so pin SDPA locally. See human-docs/supported-matrix.md.
ATTN="${HALO_ATTN:-sdpa}"

# qwen3-4b LoRA peaks at 25.4 GiB as written (batch 4) and fits the 5090's 32 GB.
# On a 24 GB card use: --per_device_train_batch_size=1 --gradient_accumulation_steps=16
EXTRA_ARGS="${HALO_EXTRA:-}"

echo "config : $CONFIG"
echo "scratch: $DATA_ROOT"
echo "attn   : $ATTN  (FA4 is not available on compute capability 12.x)"
echo "gpus   : $(docker info --format '{{.NCPU}}' 2>/dev/null || echo '?')"

exec docker run --rm -it \
  --name halo-local \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --shm-size=16g \
  --env-file .env \
  -e PYTHONPATH=/workspace \
  -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HALO_DATA_ROOT="$DATA_ROOT" \
  -e HF_HOME="$DATA_ROOT/hf" \
  -e HF_DATASETS_CACHE="$DATA_ROOT/hf/datasets" \
  -e TMPDIR="$DATA_ROOT/tmp" \
  -v "$REPO_ROOT":/workspace \
  -v "$DATA_ROOT":"$DATA_ROOT" \
  -w /workspace \
  halo:blackwell \
  bash -lc "python scripts/training/sft.py '$CONFIG' --attn_implementation '$ATTN' $EXTRA_ARGS"
