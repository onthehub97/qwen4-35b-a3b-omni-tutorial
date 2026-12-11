#!/usr/bin/env bash
# Start or seamlessly resume Stage 1A English ASR + Emotion training on Apple Silicon MLX.
# Press Ctrl+C anytime — it finishes the current micro-batch, atomically saves
# checkpoints/stage1a_en/latest (weights + AdamW moments + exact batch position),
# and resumes from the exact step next time you run this script.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${MLX_PYTHON:-omlx-cluster-python}"

exec "$PY" -u \
  "$ROOT/src/train_mlx_stage1.py" \
  --train-jsonl "$ROOT/data/stage1a_en/train_aut.jsonl" \
  --eval-jsonl  "$ROOT/data/stage1a_en/eval_aut.jsonl" \
  --out-dir     "$ROOT/checkpoints/stage1a_en" \
  --auto-resume \
  --epochs 1 \
  --micro-batch 4 \
  --grad-accum 4 \
  --lr 4e-4 \
  --min-lr 2e-5 \
  --eval-every 150 \
  --eval-samples 100 \
  --save-latest-every 25 \
  --save-every 300 \
  --log-every 10 \
  "$@"
