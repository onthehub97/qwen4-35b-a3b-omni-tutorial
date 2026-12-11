#!/usr/bin/env python3
"""
End-to-End Audio Evaluation & Live Inference for MLX Qwen4-Omni.

Loads:
  1. Standalone MLX Qwen3-Omni AuT encoder (`checkpoints/aut_encoder`)
  2. Trained SwiGLU projector (`checkpoints/stage1a_en/best/projector.safetensors`)
  3. Frozen Qwen4-35B-A3B (`oQ8e` / `MLX-4bit`) with fast KV-cached generation

Runs:
  - Single-file inference (`--wav path/to/file.wav --prompt "..."`)
  - Or full held-out Stage 1A eval (`--eval-jsonl data/stage1a_en/eval_aut.jsonl`):
      * LibriSpeech held-out WER
      * Unseen-speaker RAVDESS, CREMA-D & Expresso emotion recognition accuracy + transcript WER

Usage:
    "${MLX_PYTHON:-omlx-cluster-python}" scripts/eval_audio_sample.py \
        --projector checkpoints/stage1a_en/best \
        --eval-jsonl data/stage1a_en/eval_aut.jsonl \
        --max-eval 100
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.mlx_aut_encoder import AuTMelExtractor, load_aut_encoder_mlx, load_wav_16k
from src.train_mlx_stage1 import ShardedFeatureLoader, SwiGLUAudioProjector


def normalize_text(s: str) -> list[str]:
    s = re.sub(r"<user_state[^>]*>", "", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s.lower())
    return s.split()


def word_error_rate(ref: str, hyp: str) -> tuple[int, int]:
    r = normalize_text(ref)
    h = normalize_text(hyp)
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)], len(r)


def parse_emotion_tag(s: str) -> str | None:
    m = re.search(r'emotion="([^"]+)"', s)
    return m.group(1).strip().lower() if m else None


def load_qwen4_inference(model_path: str):
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm import load
    from transformers import AutoTokenizer

    model, _ = load(model_path)
    lm = model.language_model
    if hasattr(model, "vision_tower"):
        del model.vision_tower
    del model
    mx.clear_cache()
    lm.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tc = lm.args
    eos_ple_id = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else int(tc.eos_token_id)
    return lm, tokenizer, eos_ple_id


def greedy_generate(
    lm,
    tokenizer,
    projector: SwiGLUAudioProjector,
    audio_emb: mx.array,
    prompt: str,
    eos_ple_id: int,
    max_new_tokens: int = 96,
) -> str:
    prefix_str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    mid_str = f"<|audio_end|>\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"

    prefix_ids = mx.array([tokenizer.encode(prefix_str, add_special_tokens=False)], dtype=mx.int32)
    mid_ids = mx.array([tokenizer.encode(mid_str, add_special_tokens=False)], dtype=mx.int32)

    proj_audio = projector(audio_emb).astype(mx.bfloat16)
    prefix_emb = lm.model.embed_tokens(prefix_ids).astype(mx.bfloat16)
    mid_emb = lm.model.embed_tokens(mid_ids).astype(mx.bfloat16)
    inputs_embeds = mx.concatenate([prefix_emb, proj_audio, mid_emb], axis=1)

    aud_ple = mx.full((1, proj_audio.shape[1]), eos_ple_id, dtype=mx.int32)
    ple_ids = mx.concatenate([prefix_ids, aud_ple, mid_ids], axis=1)

    cache = lm.make_cache()
    seq_len = inputs_embeds.shape[1]
    pos_1d = mx.arange(seq_len, dtype=mx.int32)[None, None, :]
    position_ids = mx.tile(pos_1d, (3, 1, 1))
    hidden = lm.model(ple_ids, inputs_embeds=inputs_embeds, cache=cache, position_ids=position_ids)
    logits = lm.lm_head(hidden[:, -1:, :])
    next_tok = int(mx.argmax(logits[0, -1]).item())

    stop_ids = {tokenizer.eos_token_id, eos_ple_id, 248046, 248044}
    generated = []
    cur_pos = seq_len

    for _ in range(max_new_tokens):
        if next_tok in stop_ids:
            break
        generated.append(next_tok)
        tok_arr = mx.array([[next_tok]], dtype=mx.int32)
        pos_step = mx.full((3, 1, 1), cur_pos, dtype=mx.int32)
        hidden = lm.model(tok_arr, cache=cache, position_ids=pos_step)
        logits = lm.lm_head(hidden)
        next_tok = int(mx.argmax(logits[0, -1]).item())
        cur_pos += 1

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained MLX Qwen4-Omni audio projector.")
    parser.add_argument("--projector", required=True, type=Path, help="Dir containing projector.safetensors + config.")
    parser.add_argument("--aut-dir", default=REPO_ROOT / "checkpoints" / "aut_encoder", type=Path)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--wav", type=Path, default=None)
    parser.add_argument("--prompt", default="Listen to the audio, identify the speaker's vocal emotion and delivery style, and transcribe what they said.")
    parser.add_argument("--max-eval", type=int, default=60)
    args = parser.parse_args()

    cfg = json.loads((args.projector / "projector_config.json").read_text())
    projector = SwiGLUAudioProjector(cfg["audio_dim"], cfg["proj_hidden"], cfg["hidden_size"])
    projector.load_weights(list(mx.load(str(args.projector / "projector.safetensors")).items()), strict=True)
    projector.eval()
    mx.eval(projector.parameters())

    lm, tokenizer, eos_ple_id = load_qwen4_inference(cfg["backbone_path"])

    if args.wav:
        enc = load_aut_encoder_mlx(args.aut_dir, dtype=mx.bfloat16, freeze=True)
        mel_ext = AuTMelExtractor(args.aut_dir)
        wav = load_wav_16k(args.wav)
        mel, mask = mel_ext.extract(wav)
        aud_emb = enc(mel, mask)[None, :, :].astype(mx.bfloat16)
        t0 = time.perf_counter()
        out = greedy_generate(lm, tokenizer, projector, aud_emb, args.prompt, eos_ple_id)
        print(f"Latency: {time.perf_counter() - t0:.2f}s\nOutput:\n{out}")
        return

    if not args.eval_jsonl:
        raise SystemExit("Pass either --wav or --eval-jsonl.")

    records = [json.loads(l) for l in args.eval_jsonl.read_text().splitlines() if l.strip()]
    by_src: dict[str, list[dict]] = {}
    for r in records:
        by_src.setdefault(r["source"], []).append(r)

    per_src = max(5, args.max_eval // max(1, len(by_src)))
    chosen = []
    for src, items in by_src.items():
        chosen.extend(items[:per_src])

    wer_errs = {src: [0, 0] for src in by_src}
    emo_hits = {src: [0, 0] for src in by_src}

    feat_loader = ShardedFeatureLoader(max_open_shards=4)
    print(f"\n=== Evaluating {len(chosen)} Held-Out Audio Clips ===")
    for idx, rec in enumerate(chosen, 1):
        aud_emb = feat_loader.load(rec)[None, :, :].astype(mx.bfloat16)
        hyp = greedy_generate(lm, tokenizer, projector, aud_emb, rec["prompt"], eos_ple_id)
        src = rec["source"]
        e, n = word_error_rate(rec["transcript"], hyp)
        wer_errs[src][0] += e
        wer_errs[src][1] += n

        pred_emo = parse_emotion_tag(hyp)
        if rec["task"] == "emotion_asr":
            emo_hits[src][1] += 1
            if pred_emo == rec["emotion"]:
                emo_hits[src][0] += 1

        if idx <= 12 or (src == "ravdess" and emo_hits[src][1] <= 8):
            print(f"[{src}] ({rec['emotion']}) REF: {rec['target']}")
            print(f"               HYP: {hyp}\n")

    print("=== Summary Metrics ===")
    for src in sorted(by_src):
        errs, total = wer_errs[src]
        wer = 100.0 * errs / max(1, total)
        line = f"  {src:14s} | WER: {wer:5.2f}% ({errs}/{total} words)"
        if emo_hits[src][1] > 0:
            acc = 100.0 * emo_hits[src][0] / emo_hits[src][1]
            line += f" | Emotion Acc: {acc:5.1f}% ({emo_hits[src][0]}/{emo_hits[src][1]})"
        print(line)


if __name__ == "__main__":
    main()
