#!/usr/bin/env bash
# End-to-end Stage 1B launcher (run after Stage 1A completes):
#   1. Precomputes AuT embeddings for general audio/music and call-center/telephony clips
#   2. Runs emotion-conditioned on-policy distillation against local oMLX Qwen4-35B-A3B
#   3. Builds the balanced ~51.4K 4-pillar Stage 1B mix
#   4. Launches resumable Stage 1B training (Ctrl+C safe, auto-saves latest/ every 25 steps)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${MLX_PYTHON:-omlx-cluster-python}"
CONCURRENCY="${DISTILL_CONCURRENCY:-8}"

echo "=== [1/4] Precomputing AuT embeddings for Stage 1B general audio + call-center ==="
"$PY" -u "$ROOT/scripts/precompute_aut_shards.py" \
  --data-dir "$ROOT/data/stage1b_general" \
  --shard-size 1000
"$PY" -u "$ROOT/scripts/precompute_aut_shards.py" \
  --data-dir "$ROOT/data/stage1b_callcenter" \
  --shard-size 1000

echo "=== [2/4] Generating emotion-conditioned teacher responses via local oMLX ==="
echo "    (Make sure oMLX is serving Qwen4-35B-A3B at http://127.0.0.1:8000 before this step)"
python3 -u "$ROOT/scripts/distill_m3_ultra.py" \
  --input "$ROOT/data/stage1b_distill/distill_inputs_eval.jsonl" \
  --output "$ROOT/data/stage1b_distill/distilled_eval.jsonl" \
  --concurrency "$CONCURRENCY"
python3 -u "$ROOT/scripts/distill_m3_ultra.py" \
  --input "$ROOT/data/stage1b_distill/distill_inputs_train.jsonl" \
  --output "$ROOT/data/stage1b_distill/distilled_train.jsonl" \
  --concurrency "$CONCURRENCY"

echo "=== [3/4] Assembling balanced 4-pillar Stage 1B mix (~51.4K clips) ==="
python3 "$ROOT/scripts/mix_stage1b_dataset.py"

echo "=== [4/4] Launching resumable Stage 1B MLX training ==="
echo "    (Stop or unload oMLX before training if free unified memory < 65 GiB)"
exec "$PY" -u "$ROOT/src/train_mlx_stage1.py" \
  --train-jsonl "$ROOT/data/stage1b_mix/train_aut.jsonl" \
  --eval-jsonl  "$ROOT/data/stage1b_mix/eval_aut.jsonl" \
  --out-dir     "$ROOT/checkpoints/stage1b_omni" \
  --auto-resume \
  --init-from   "$ROOT/checkpoints/stage1a_en/best/projector.safetensors" \
  --epochs 1 \
  --micro-batch 4 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --min-lr 1.0e-5 \
  --eval-every 150 \
  --eval-samples 120 \
  --save-latest-every 25 \
  --save-every 300 \
  --log-every 10 \
  "$@"
