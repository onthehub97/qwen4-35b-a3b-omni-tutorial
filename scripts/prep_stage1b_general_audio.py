#!/usr/bin/env python3
"""
Download & extract Stage 1B General Audio + Non-Verbal + Music + Audio-QA clips
into `data/stage1b_general` (~9,469 train + 450 eval clips).

Sources (~8.5 GB temporary parquet -> ~2.5 GB compact 16 kHz mono FLAC):
  1. lmms-lab-audio/vocalsound     -> ~3,200 train + 150 eval (cough, laugh, sigh, sneeze, sniff, throat clear)
  2. OpenSound/AudioCaps (35 sh.)  -> ~3,500 train + 100 eval (environmental sound captioning)
  3. lmms-lab-audio/ClothoAQA      -> filtered train + 100 eval (open audio question answering)
  4. mahendra0203/musiccaps_processed_full -> ~2,500 train + 100 eval (music genre/instrument/mood captioning)

Usage:
    python3 -u scripts/prep_stage1b_general_audio.py --cleanup-hf-cache
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf_cache_s1b"))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from tqdm import tqdm


TARGET_SR = 16000
MAX_DURATION_S = 18.0
MIN_DURATION_S = 0.5

VOCAL_PROMPTS = [
    "Identify the non-verbal vocal sound in this audio.",
    "What human vocal sound do you hear in this clip?",
    "Listen to the audio and describe the non-speech vocalization.",
]
SOUND_PROMPTS = [
    "Listen to the audio and describe what you hear.",
    "Describe the sounds and acoustic scene in this audio clip.",
    "What is happening in this audio recording?",
]
MUSIC_PROMPTS = [
    "Listen to this music clip and describe its genre, instruments, and mood.",
    "Describe the musical characteristics and atmosphere of this audio.",
    "What kind of music is playing in this audio?",
]


def decode_audio_16k(audio_cell: dict) -> np.ndarray | None:
    raw_bytes = audio_cell.get("bytes")
    if not raw_bytes:
        return None
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    dur = len(wav) / TARGET_SR
    if dur < MIN_DURATION_S or dur > MAX_DURATION_S:
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return wav


def list_parquet_shards(dataset_id: str, config: str, split: str) -> list[str]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    data = json.loads(urllib.request.urlopen(url).read())
    matches = [
        f"{f['config']}/{f['split']}/{f['filename']}"
        for f in data["parquet_files"]
        if f["config"] == config and f["split"] == split
    ]
    return sorted(matches)


def download_shard(dataset_id: str, rel_path: str) -> str:
    return hf_hub_download(
        repo_id=dataset_id,
        repo_type="dataset",
        filename=rel_path,
        revision="refs/convert/parquet",
    )


def save_flac(wav: np.ndarray, out_path: Path) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, TARGET_SR, format="FLAC", subtype="PCM_16")
    return round(len(wav) / TARGET_SR, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=REPO_ROOT / "data" / "stage1b_general", type=Path)
    parser.add_argument("--cleanup-hf-cache", action="store_true")
    args = parser.parse_args()

    rng = random.Random(101)
    out_dir: Path = args.out_dir
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    train_records: list[dict] = []
    eval_records: list[dict] = []

    # ------------------------------------------------------------------
    # 1. VocalSound (non-verbal human vocalizations: cough, laugh, sigh, etc.)
    # ------------------------------------------------------------------
    print("\n[1/4] Processing VocalSound (lmms-lab-audio/vocalsound)...")
    for split, target_list, limit in [("test", train_records, 3200), ("val", eval_records, 150)]:
        shards = list_parquet_shards("lmms-lab-audio/vocalsound", "default", split)
        pq_path = download_shard("lmms-lab-audio/vocalsound", shards[0])
        tbl = pq.read_table(pq_path, columns=["audio", "spk_id", "answer"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        cnt = 0
        for i in tqdm(idxs, desc=f"VocalSound ({split})", leave=False):
            if cnt >= limit:
                break
            ans = (tbl["answer"][i].as_py() or "").strip()
            if not ans:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            spk = str(tbl["spk_id"][i].as_py() or "unk")
            rec_id = f"vs_{split}_{spk}_{i:05d}"
            out_flac = audio_dir / "vocalsound" / split / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            lbl = ans.lower()
            target_list.append(
                {
                    "id": rec_id,
                    "source": "vocalsound",
                    "task": "nonverbal",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "label": lbl,
                    "prompt": rng.choice(VOCAL_PROMPTS),
                    "target": f'<audio_event type="{lbl}" />\nThe speaker makes a {lbl} sound (non-verbal vocalization, no spoken words).',
                }
            )
            cnt += 1
        print(f"      VocalSound {split}: {cnt} clips")

    # ------------------------------------------------------------------
    # 2. AudioCaps (environmental sound captioning: 35 train shards + 2 test shards)
    # ------------------------------------------------------------------
    print("\n[2/4] Processing AudioCaps (OpenSound/AudioCaps)...")
    ac_train_shards = list_parquet_shards("OpenSound/AudioCaps", "default", "train")[:35]
    ac_cnt = 0
    for s_idx, rel in enumerate(ac_train_shards):
        if ac_cnt >= 3500:
            break
        pq_path = download_shard("OpenSound/AudioCaps", rel)
        tbl = pq.read_table(pq_path, columns=["audiocap_id", "caption", "audio"])
        for i in range(tbl.num_rows):
            if ac_cnt >= 3500:
                break
            cap = (tbl["caption"][i].as_py() or "").strip()
            if not cap:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            aid = str(tbl["audiocap_id"][i].as_py() or f"{s_idx}_{i}")
            rec_id = f"ac_tr_{aid}"
            out_flac = audio_dir / "audiocaps" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            if not cap.endswith("."):
                cap += "."
            train_records.append(
                {
                    "id": rec_id,
                    "source": "audiocaps",
                    "task": "audio_caption",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "caption": cap,
                    "prompt": rng.choice(SOUND_PROMPTS),
                    "target": cap,
                }
            )
            ac_cnt += 1
    print(f"      AudioCaps train: {ac_cnt} clips")

    ac_test_shards = list_parquet_shards("OpenSound/AudioCaps", "default", "test")[:2]
    ac_ev = 0
    for s_idx, rel in enumerate(ac_test_shards):
        if ac_ev >= 100:
            break
        pq_path = download_shard("OpenSound/AudioCaps", rel)
        tbl = pq.read_table(pq_path, columns=["audiocap_id", "caption", "audio"])
        for i in range(tbl.num_rows):
            if ac_ev >= 100:
                break
            cap = (tbl["caption"][i].as_py() or "").strip()
            if not cap:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            aid = str(tbl["audiocap_id"][i].as_py() or f"{s_idx}_{i}")
            rec_id = f"ac_ev_{aid}"
            out_flac = audio_dir / "audiocaps_eval" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            if not cap.endswith("."):
                cap += "."
            eval_records.append(
                {
                    "id": rec_id,
                    "source": "audiocaps",
                    "task": "audio_caption",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "caption": cap,
                    "prompt": SOUND_PROMPTS[0],
                    "target": cap,
                }
            )
            ac_ev += 1
    print(f"      AudioCaps eval: {ac_ev} clips")

    # ------------------------------------------------------------------
    # 3. ClothoAQA (direct audio question answering)
    # ------------------------------------------------------------------
    print("\n[3/4] Processing ClothoAQA (lmms-lab-audio/ClothoAQA)...")
    for split, max_shards, target_list, limit in [
        ("clotho_aqa_test_filtered", 6, train_records, 1500),
        ("clotho_aqa_val_filtered", 2, eval_records, 100),
    ]:
        shards = list_parquet_shards("lmms-lab-audio/ClothoAQA", "clotho_aqa", split)[:max_shards]
        cnt = 0
        for s_idx, rel in enumerate(shards):
            if cnt >= limit:
                break
            pq_path = download_shard("lmms-lab-audio/ClothoAQA", rel)
            tbl = pq.read_table(pq_path, columns=["audio", "question", "answer"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            for i in idxs:
                if cnt >= limit:
                    break
                q = (tbl["question"][i].as_py() or "").strip()
                a = (tbl["answer"][i].as_py() or "").strip()
                if not q or not a:
                    continue
                wav = decode_audio_16k(tbl["audio"][i].as_py())
                if wav is None:
                    continue
                rec_id = f"caqa_{split[:4]}_{s_idx:02d}_{i:05d}"
                out_flac = audio_dir / "clotho_aqa" / split[:4] / f"{rec_id}.flac"
                dur = save_flac(wav, out_flac)
                a_fmt = a[0].upper() + a[1:] if len(a) > 1 else a.upper()
                if not a_fmt.endswith("."):
                    a_fmt += "."
                target_list.append(
                    {
                        "id": rec_id,
                        "source": "clotho_aqa",
                        "task": "audio_qa",
                        "audio_path": str(out_flac),
                        "duration_s": dur,
                        "question": q,
                        "prompt": f"Listen to the audio and answer the question concisely: {q}",
                        "target": a_fmt,
                    }
                )
                cnt += 1
        print(f"      ClothoAQA {split}: {cnt} clips")

    # ------------------------------------------------------------------
    # 4. MusicCaps (all 7 shards -> 2,500 train + 100 held-out eval)
    # ------------------------------------------------------------------
    print("\n[4/4] Processing MusicCaps (mahendra0203/musiccaps_processed_full)...")
    mc_shards = list_parquet_shards("mahendra0203/musiccaps_processed_full", "default", "train")
    mc_all = []
    for s_idx, rel in enumerate(mc_shards):
        pq_path = download_shard("mahendra0203/musiccaps_processed_full", rel)
        tbl = pq.read_table(pq_path, columns=["audio", "caption", "youtube_id"])
        for i in range(tbl.num_rows):
            if len(mc_all) >= 2600:
                break
            cap = (tbl["caption"][i].as_py() or "").strip()
            if not cap:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            yid = str(tbl["youtube_id"][i].as_py() or f"{s_idx}_{i}")
            rec_id = f"mc_{s_idx:02d}_{i:04d}_{yid[:8]}"
            out_flac = audio_dir / "musiccaps" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            mc_all.append(
                {
                    "id": rec_id,
                    "source": "musiccaps",
                    "task": "music_caption",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "caption": cap,
                    "prompt": rng.choice(MUSIC_PROMPTS),
                    "target": cap,
                }
            )
    rng.shuffle(mc_all)
    eval_records.extend(mc_all[:100])
    train_records.extend(mc_all[100:2600])
    print(f"      MusicCaps collected: {len(mc_all[100:2600])} train, {len(mc_all[:100])} eval")

    rng.shuffle(train_records)
    train_jsonl = out_dir / "train.jsonl"
    eval_jsonl = out_dir / "eval.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with eval_jsonl.open("w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if args.cleanup_hf_cache:
        cache_dir = Path(os.environ["HF_HOME"])
        if cache_dir.exists():
            print(f"Cleaning up HF parquet cache at {cache_dir}...")
            shutil.rmtree(cache_dir, ignore_errors=True)

    by_src = {}
    tot_hrs = 0.0
    for r in train_records:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
        tot_hrs += float(r["duration_s"]) / 3600.0
    print("\n=== Stage 1B General Audio Ready ===")
    print(f"Train: {len(train_records)} clips ({tot_hrs:.1f} hours) -> {train_jsonl}")
    print(f"Eval:  {len(eval_records)} clips -> {eval_jsonl}")
    print(f"Train breakdown: {by_src}")


if __name__ == "__main__":
    main()
