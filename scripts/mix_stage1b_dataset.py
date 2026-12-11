#!/usr/bin/env python3
"""
Assemble the final balanced 4-pillar Stage 1B training & evaluation JSONL manifests
(~51.4K train clips + 400 stratified eval clips):
  - Pillar 1 (~35%): Emotion- & pace-conditioned voice-agent distillation
  - Pillar 2 (~27%): Call-center turn-taking, disfluency, telephony, AMD & tones
  - Pillar 3 (~20%): Stage 1A ASR & emotion experience replay
  - Pillar 4 (~18%): General audio, VocalSound non-verbals, MusicCaps & ClothoAQA

Run after:
  1. `precompute_aut_shards.py --data-dir data/stage1b_general`
  2. `precompute_aut_shards.py --data-dir data/stage1b_callcenter`
  3. `distill_m3_ultra.py --input data/stage1b_distill/distill_inputs_train.jsonl --output data/stage1b_distill/distilled_train.jsonl`
  4. `distill_m3_ultra.py --input data/stage1b_distill/distill_inputs_eval.jsonl  --output data/stage1b_distill/distilled_eval.jsonl`
"""

from __future__ import annotations

import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required manifest: {path}")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def stratified_sample(rows: list[dict], total: int, rng: random.Random, key: str = "source") -> list[dict]:
    """Sample up to `total` items evenly across every unique `key` bucket."""
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        buckets.setdefault(str(r.get(key, "unknown")), []).append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out: list[dict] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(out) < total:
        progressed = False
        for k in keys:
            if idx < len(buckets[k]) and len(out) < total:
                out.append(buckets[k][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return out


def main() -> None:
    rng = random.Random(2026)
    base = REPO_ROOT / "data"
    out_dir = base / "stage1b_mix"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Distilled voice-agent examples (~18K train, ~120 eval)
    dist_in_tr = {r["id"]: r for r in load_jsonl(base / "stage1b_distill/distill_inputs_train.jsonl")}
    dist_out_tr = load_jsonl(base / "stage1b_distill/distilled_train.jsonl")
    dist_train = []
    for out_r in dist_out_tr:
        src_r = dist_in_tr.get(out_r["id"])
        if not src_r or not out_r.get("student_target"):
            continue
        dist_train.append(
            {
                "id": out_r["id"],
                "source": f"distill_{src_r['source']}",
                "task": src_r["task"],
                "audio_path": src_r["audio_path"],
                "feat_shard": src_r["feat_shard"],
                "feat_key": src_r["feat_key"],
                "num_audio_tokens": src_r["num_audio_tokens"],
                "duration_s": src_r["duration_s"],
                "transcript": src_r["transcript"],
                "emotion": src_r["emotion"],
                "prompt": src_r["student_prompt"],
                "target": out_r["student_target"],
            }
        )

    dist_in_ev = {r["id"]: r for r in load_jsonl(base / "stage1b_distill/distill_inputs_eval.jsonl")}
    dist_out_ev = load_jsonl(base / "stage1b_distill/distilled_eval.jsonl")
    dist_eval = []
    for out_r in dist_out_ev:
        src_r = dist_in_ev.get(out_r["id"])
        if not src_r or not out_r.get("student_target"):
            continue
        dist_eval.append(
            {
                "id": out_r["id"],
                "source": "distill_eval",
                "task": src_r["task"],
                "audio_path": src_r["audio_path"],
                "feat_shard": src_r["feat_shard"],
                "feat_key": src_r["feat_key"],
                "num_audio_tokens": src_r["num_audio_tokens"],
                "duration_s": src_r["duration_s"],
                "transcript": src_r["transcript"],
                "emotion": src_r["emotion"],
                "prompt": src_r["student_prompt"],
                "target": out_r["student_target"],
            }
        )

    # 2. General audio + VocalSound + ClothoAQA + MusicCaps (~9.5K train, ~450 eval)
    gen_train = load_jsonl(base / "stage1b_general/train_aut.jsonl")
    gen_eval = load_jsonl(base / "stage1b_general/eval_aut.jsonl")

    # 3. Call-center + Natural Turn-Taking + Disfluency + Telephony/AMD + DTMF (~13.9K train, ~640 eval)
    cc_train = load_jsonl(base / "stage1b_callcenter/train_aut.jsonl")
    cc_eval = load_jsonl(base / "stage1b_callcenter/eval_aut.jsonl")

    # 4. Stage 1A ASR + Emotion replay (~10K balanced so ASR WER never regresses)
    s1a_train = load_jsonl(base / "stage1a_en/train_aut.jsonl")
    s1a_eval = load_jsonl(base / "stage1a_en/eval_aut.jsonl")
    rng.shuffle(s1a_train)
    replay_ls = [r for r in s1a_train if r["source"] == "librispeech"][:6500]
    replay_emo = [r for r in s1a_train if r["source"] != "librispeech"][:3500]
    replay_train = replay_ls + replay_emo

    combined_train = dist_train + cc_train + replay_train + gen_train
    rng.shuffle(combined_train)

    # Balanced multi-capability eval stratified evenly across EVERY source
    combined_eval = (
        stratified_sample(s1a_eval, 100, rng)
        + stratified_sample(dist_eval, 60, rng)
        + stratified_sample(cc_eval, 160, rng)
        + stratified_sample(gen_eval, 80, rng)
    )
    rng.shuffle(combined_eval)

    tr_out = out_dir / "train_aut.jsonl"
    ev_out = out_dir / "eval_aut.jsonl"
    with tr_out.open("w", encoding="utf-8") as f:
        for r in combined_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with ev_out.open("w", encoding="utf-8") as f:
        for r in combined_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=== Stage 1B Balanced Mix Ready ===")
    print(f"  Distilled voice-agent: {len(dist_train):6d} ({100*len(dist_train)/len(combined_train):.1f}%)")
    print(f"  Call-center & tones:   {len(cc_train):6d} ({100*len(cc_train)/len(combined_train):.1f}%)")
    print(f"  Stage 1A ASR+Emo repl: {len(replay_train):6d} ({100*len(replay_train)/len(combined_train):.1f}%)")
    print(f"  General audio + music: {len(gen_train):6d} ({100*len(gen_train)/len(combined_train):.1f}%)")
    print(f"  TOTAL TRAIN:           {len(combined_train):6d} -> {tr_out}")
    print(f"  TOTAL EVAL:            {len(combined_eval):6d} -> {ev_out}")


if __name__ == "__main__":
    main()
