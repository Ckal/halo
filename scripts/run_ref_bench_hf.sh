#!/usr/bin/env bash
# Run the Halo competition's reference benchmark on Hugging Face Jobs.
#
# Why HF Jobs: `run.hardware` in competition/submission.yaml accepts only
# H100 | H200 | B200 | B300 | RTX 6000 PRO. The local RTX 5090 is not a reportable tier
# (and is currently busy with another workload), so the submission's numbers come from
# `rtx-pro-6000` — cc 12.0, the same SM120 architecture as the 5090, so it is also the
# right proxy for the local dev loop.
#
# Usage:
#   bash scripts/run_ref_bench_hf.sh <row> [points] [repeats] [flavor] [branch]
#
# Examples:
#   bash scripts/run_ref_bench_hf.sh qwen3-4b-sft-1gpu                      # all 12 points
#   bash scripts/run_ref_bench_hf.sh qwen3-4b-sft-1gpu 4096x1 3            # diagnostic
#
# Notes:
#   - `--points all` (the default) is what a submission needs: compare.py:390 records any
#     unselected row point in `points_missing`, and judging.py:748-749 turns that into a
#     problem, so a partial run produces NO result block.
#   - The judge rerun costs 30 minutes total, but a full 12-point sweep with
#     --repeats 3 is 72 measured launches plus the base-side max-batch probe
#     (up to max_batch_probe: 6 full launches per sequence length): budget ~8-12 GPU-hours.
set -euo pipefail

ROW="${1:-qwen3-4b-sft-1gpu}"
POINTS="${2:-all}"
REPEATS="${3:-3}"
FLAVOR="${4:-rtx-pro-6000}"
BRANCH="${5:-work}"
BASE_COMMIT="d18283633f241412d888c2d9a3c3858698be38bd"
REPO_URL="${HALO_REPO_URL:-https://github.com/Ckal/halo-private.git}"

if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI not found; install with: pip install -U huggingface_hub" >&2
  exit 1
fi
if [ ! -f "$HOME/.cache/huggingface/token" ]; then
  echo "no HF token at ~/.cache/huggingface/token" >&2
  exit 1
fi
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"

POINTS_ARG=""
if [ "$POINTS" != "all" ]; then
  POINTS_ARG="--points $POINTS"
fi

echo "row=$ROW points=$POINTS repeats=$REPEATS flavor=$FLAVOR branch=$BRANCH"
echo "base=$BASE_COMMIT"

hf jobs run "$FLAVOR" \
  "public.ecr.aws/whitecircle/halo:blackwell-1.3.0" \
  --secret GITHUB_TOKEN="$(cat "$HOME/.cache/huggingface/token")" \
  --secret HF_TOKEN \
  --timeout 86400 \
  "bash -lc" "set -e; cd /tmp; git clone ${REPO_URL} repo 2>&1 | tail -3; cd repo; git checkout ${BRANCH}; git log --oneline -1; nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv; export HF_HOME=/tmp/hf; mkdir -p \$HF_HOME; python scripts/benchmarks/reference/compare.py run ${ROW} --base ${BASE_COMMIT} ${POINTS_ARG} --repeats ${REPEATS} --root /tmp/ref"
