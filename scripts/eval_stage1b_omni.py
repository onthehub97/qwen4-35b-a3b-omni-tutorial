#!/usr/bin/env python3
"""
Comprehensive Multi-Capability Stage 1B Evaluation Suite for MLX Qwen4-Omni.

Evaluates a trained SwiGLU audio projector across all held-out Stage 1B domains:
  1. Speech ASR WER (LibriSpeech clean/other, Vystadial telephony, AMI far-field,
     DisfluencySpeech, noisy-scene speech, Expresso, RAVDESS, CREMA-D)
  2. Speech Emotion Recognition Accuracy (unseen RAVDESS 8-class, CREMA-D 6-class,
     Expresso, and voice-agent distillation emotion tags)
  3. Call-Center Turn-Taking Accuracy (Smart-Turn complete vs incomplete)
  4. Call-Center AMD Accuracy (human / voicemail / ivr / answering_machine)
  5. Telephony Progress Tones & DTMF Detection Accuracy
     (dial_tone, ringback, busy_signal, voicemail_beep, dtmf)
  6. Broken-Line Unintelligible Recovery Accuracy
  7. Non-Verbal Vocalization Accuracy (VocalSound 6-class)
  8. General Audio, Music & QA (AudioCaps, MusicCaps, ClothoAQA samples)

Usage:
    "${MLX_PYTHON:-omlx-cluster-python}" -u scripts/eval_stage1b_omni.py \
      --projector checkpoints/stage1b_omni/best \
      --per-source 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts.eval_audio_sample import greedy_generate, load_qwen4_inference, word_error_rate
from src.train_mlx_stage1 import ShardedFeatureLoader, SwiGLUAudioProjector


def parse_attr(text: str, tag: str, attr: str) -> str | None:
    m = re.search(rf"<{tag}\b[^>]*\b{attr}=\"([^\"]+)\"", text)
    return m.group(1).strip().lower() if m else None


def parse_dtmf_keys(text: str) -> str | None:
    m = re.search(r'<telephony_tone\b[^>]*\bkeys="([^"]+)"', text)
    return m.group(1).strip() if m else None


def strip_leading_tags(text: str) -> str:
    return re.sub(r"^\s*(?:<[^>]+>\s*)+", "", text).strip()


def token_f1(ref: str, hyp: str) -> float:
    r_toks = re.findall(r"[a-z0-9]+", ref.lower())
    h_toks = re.findall(r"[a-z0-9]+", hyp.lower())
    if not r_toks or not h_toks:
        return 0.0
    r_set: dict[str, int] = {}
    for t in r_toks:
        r_set[t] = r_set.get(t, 0) + 1
    overlap = 0
    for t in h_toks:
        if r_set.get(t, 0) > 0:
            overlap += 1
            r_set[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(h_toks)
    rec = overlap / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive Stage 1B evaluation for MLX Qwen4-Omni.")
    parser.add_argument("--projector", required=True, type=Path, help="Checkpoint dir with projector.safetensors.")
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=REPO_ROOT / "data" / "stage1b_mix" / "eval_aut.jsonl",
        help="Primary stratified Stage 1B eval JSONL.",
    )
    parser.add_argument(
        "--extra-eval-jsonls",
        nargs="*",
        type=Path,
        default=[
            REPO_ROOT / "data" / "stage1a_en" / "eval_aut.jsonl",
            REPO_ROOT / "data" / "stage1b_callcenter" / "eval_aut.jsonl",
            REPO_ROOT / "data" / "stage1b_general" / "eval_aut.jsonl",
        ],
        help="Optional additional eval manifests to ensure rich per-source coverage.",
    )
    parser.add_argument("--per-source", type=int, default=20, help="Max eval clips per source bucket.")
    parser.add_argument("--dtmf-max", type=int, default=30, help="Extra telephony_tones clips for DTMF/tone accuracy.")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save full predictions & summary.")
    args = parser.parse_args()

    cfg = json.loads((args.projector / "projector_config.json").read_text())
    projector = SwiGLUAudioProjector(cfg["audio_dim"], cfg["proj_hidden"], cfg["hidden_size"])
    projector.load_weights(list(mx.load(str(args.projector / "projector.safetensors")).items()), strict=True)
    projector.eval()
    mx.eval(projector.parameters())

    lm, tokenizer, eos_ple_id = load_qwen4_inference(cfg["backbone_path"])

    seen_ids: set[str] = set()
    by_src: dict[str, list[dict[str, Any]]] = {}
    for p in [args.eval_jsonl, *(args.extra_eval_jsonls or [])]:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            by_src.setdefault(r["source"], []).append(r)

    chosen: list[dict[str, Any]] = []
    for src in sorted(by_src):
        limit = args.dtmf_max if src == "telephony_tones" else args.per_source
        chosen.extend(by_src[src][:limit])

    feat_loader = ShardedFeatureLoader(max_open_shards=6)
    print(f"\n=== Stage 1B Multi-Capability Eval ({len(chosen)} clips across {len(by_src)} sources) ===")

    wer_stats: dict[str, list[int]] = {}
    emo_stats: dict[str, list[int]] = {}
    turn_hits = [0, 0]
    amd_hits = [0, 0]
    tone_type_hits = [0, 0]
    dtmf_exact_hits = [0, 0]
    broken_hits = [0, 0]
    nonverbal_hits = [0, 0]
    caption_f1: dict[str, list[float]] = {}
    samples_by_src: dict[str, list[dict[str, Any]]] = {}
    all_preds: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for idx, rec in enumerate(chosen, 1):
        aud_emb = feat_loader.load(rec)[None, :, :].astype(mx.bfloat16)
        max_toks = 128 if rec.get("source") in ("distill_eval", "musiccaps", "audiocaps") else 96
        hyp = greedy_generate(lm, tokenizer, projector, aud_emb, rec["prompt"], eos_ple_id, max_new_tokens=max_toks)
        src = rec["source"]
        task = rec.get("task", "")

        if rec.get("transcript") and task in (
            "asr",
            "emotion_asr",
            "telephony_asr",
            "noisy_asr",
            "disfluency_asr",
            "noisy_scene_asr",
        ):
            e, n = word_error_rate(rec["transcript"], strip_leading_tags(hyp))
            wer_stats.setdefault(src, [0, 0])
            wer_stats[src][0] += e
            wer_stats[src][1] += n

        if rec.get("emotion") and (task == "emotion_asr" or src == "distill_eval"):
            pred_emo = parse_attr(hyp, "user_state", "emotion")
            emo_stats.setdefault(src, [0, 0])
            emo_stats[src][1] += 1
            if pred_emo == str(rec["emotion"]).lower():
                emo_stats[src][0] += 1

        if src == "smart_turn":
            pred_st = parse_attr(hyp, "turn_status", "status")
            turn_hits[1] += 1
            if pred_st == str(rec.get("turn_status", "")).lower():
                turn_hits[0] += 1

        if src == "telephony_amd":
            pred_ep = parse_attr(hyp, "call_endpoint", "type")
            amd_hits[1] += 1
            if pred_ep == str(rec.get("label", "")).lower():
                amd_hits[0] += 1

        if src == "telephony_tones":
            pred_tt = parse_attr(hyp, "telephony_tone", "type")
            ref_tt = str(rec.get("tone_type", "")).lower()
            tone_type_hits[1] += 1
            if pred_tt == ref_tt:
                tone_type_hits[0] += 1
            if ref_tt == "dtmf":
                ref_keys = parse_dtmf_keys(rec["target"])
                pred_keys = parse_dtmf_keys(hyp)
                dtmf_exact_hits[1] += 1
                if ref_keys is not None and pred_keys == ref_keys:
                    dtmf_exact_hits[0] += 1

        if src == "broken_line":
            pred_q = parse_attr(hyp, "audio_quality", "status")
            broken_hits[1] += 1
            if pred_q == "unintelligible":
                broken_hits[0] += 1

        if src == "vocalsound":
            pred_ev = parse_attr(hyp, "audio_event", "type")
            nonverbal_hits[1] += 1
            if pred_ev == str(rec.get("label", "")).lower():
                nonverbal_hits[0] += 1

        if src in ("audiocaps", "musiccaps", "clotho_aqa"):
            caption_f1.setdefault(src, []).append(token_f1(rec["target"], hyp))

        entry = {"id": rec["id"], "source": src, "task": task, "ref": rec["target"], "hyp": hyp}
        all_preds.append(entry)
        samples_by_src.setdefault(src, [])
        if len(samples_by_src[src]) < 3 or (src == "distill_eval" and len(samples_by_src[src]) < 8):
            samples_by_src[src].append(entry)

        if idx % 25 == 0 or idx == len(chosen):
            elapsed = time.perf_counter() - t0
            print(f"  Evaluated {idx}/{len(chosen)} clips ({idx / max(0.1, elapsed):.2f} clips/s)")

    print("\n================ STAGE 1B SUMMARY METRICS ================")
    print("\n[ASR Word Error Rate]")
    for src in sorted(wer_stats):
        e, n = wer_stats[src]
        print(f"  {src:22s} | WER: {100.0 * e / max(1, n):5.2f}% ({e}/{n} words)")

    print("\n[Speech Emotion Recognition]")
    for src in sorted(emo_stats):
        h, t = emo_stats[src]
        print(f"  {src:22s} | Emotion Acc: {100.0 * h / max(1, t):5.1f}% ({h}/{t})")

    print("\n[Call-Center, Telephony Tones & Non-Verbals]")
    if turn_hits[1]:
        print(f"  {'smart_turn':22s} | Turn-Taking Acc: {100.0 * turn_hits[0] / turn_hits[1]:5.1f}% ({turn_hits[0]}/{turn_hits[1]})")
    if amd_hits[1]:
        print(f"  {'telephony_amd':22s} | AMD 4-Class Acc: {100.0 * amd_hits[0] / amd_hits[1]:5.1f}% ({amd_hits[0]}/{amd_hits[1]})")
    if tone_type_hits[1]:
        print(f"  {'telephony_tones':22s} | Tone Type Acc:   {100.0 * tone_type_hits[0] / tone_type_hits[1]:5.1f}% ({tone_type_hits[0]}/{tone_type_hits[1]})")
    if dtmf_exact_hits[1]:
        print(f"  {'telephony_dtmf':22s} | DTMF Exact Seq:  {100.0 * dtmf_exact_hits[0] / dtmf_exact_hits[1]:5.1f}% ({dtmf_exact_hits[0]}/{dtmf_exact_hits[1]})")
    if broken_hits[1]:
        print(f"  {'broken_line':22s} | Unintell. Acc:   {100.0 * broken_hits[0] / broken_hits[1]:5.1f}% ({broken_hits[0]}/{broken_hits[1]})")
    if nonverbal_hits[1]:
        print(f"  {'vocalsound':22s} | Non-Verbal Acc:  {100.0 * nonverbal_hits[0] / nonverbal_hits[1]:5.1f}% ({nonverbal_hits[0]}/{nonverbal_hits[1]})")

    if caption_f1:
        print("\n[General Audio / Music / QA Token F1]")
        for src in sorted(caption_f1):
            vals = caption_f1[src]
            print(f"  {src:22s} | Mean Token F1:   {100.0 * sum(vals) / len(vals):5.1f}% (n={len(vals)})")

    print("\n================ QUALITATIVE SAMPLES ================")
    for src in sorted(samples_by_src):
        print(f"\n--- {src} ---")
        for s in samples_by_src[src]:
            print(f"  REF: {s['ref']}")
            print(f"  HYP: {s['hyp']}\n")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(
                {
                    "wer": wer_stats,
                    "emotion": emo_stats,
                    "smart_turn": turn_hits,
                    "telephony_amd": amd_hits,
                    "telephony_tones": tone_type_hits,
                    "dtmf_exact": dtmf_exact_hits,
                    "broken_line": broken_hits,
                    "vocalsound": nonverbal_hits,
                    "caption_f1": {k: sum(v) / len(v) for k, v in caption_f1.items()},
                    "predictions": all_preds,
                },
                indent=2,
            )
        )
        print(f"Saved full evaluation report to {args.save_json}")


if __name__ == "__main__":
    main()
