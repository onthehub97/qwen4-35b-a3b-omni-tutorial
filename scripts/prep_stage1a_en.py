#!/usr/bin/env python3
"""
Download & prepare the Stage 1A English ASR + Emotion Dataset (~47.7K train + 660 eval clips).

Sources (~13.5 GB temporary parquet cache -> ~4.5 GB compact 16 kHz mono FLAC):
  1. openslr/librispeech_asr (all 14 shards of train.clean.100 -> ~28,500 clips,
     25% telephony 8 kHz + noise aug; plus 100 test.clean + 100 test.other eval clips)
  2. ylacombe/expresso (all 12 shards of read/train -> ~11,476 expressive clips,
     holding out 100 eval clips)
  3. xbgoose/ravdess (both shards -> Actors 1-20 train ~1,200 clips;
     Actors 21-24 unseen-speaker eval ~240 clips)
  4. cfahlgren1/crema-d (all 4 shards -> Actors 1001-1080 train ~6,539 clips;
     Actors 1081-1091 unseen-speaker eval -> 120 balanced eval clips)

Audio is saved as compact 16 kHz mono FLAC so downstream stages can reuse raw audio directly.

Usage:
    python3 -u scripts/prep_stage1a_en.py --cleanup-hf-cache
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

# Set HF cache inside the workspace by default before importing huggingface_hub
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf_cache"))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from tqdm import tqdm


TARGET_SR = 16000
MAX_DURATION_S = 18.0
MIN_DURATION_S = 0.8

ASR_PROMPT = "Listen to the audio and transcribe it accurately."
EMO_PROMPT = (
    "Listen to the audio, identify the speaker's vocal emotion and delivery style, "
    "and transcribe what they said."
)

CANONICAL_EMOTION = {
    "anger": "angry",
    "angry": "angry",
    "fear": "fearful",
    "fearful": "fearful",
    "happy": "happy",
    "laughing": "happy",
    "sad": "sad",
    "disgust": "disgust",
    "surprised": "surprised",
    "confused": "confused",
    "calm": "calm",
    "whisper": "calm",
    "neutral": "neutral",
    "default": "neutral",
    "enunciated": "neutral",
}

CREMA_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]


def decode_audio_16k(audio_cell: dict) -> np.ndarray | None:
    raw_bytes = audio_cell.get("bytes")
    if not raw_bytes:
        return None
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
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


def apply_telephony_aug(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    """8 kHz phone-line bandwidth + realistic additive noise (10-22 dB SNR)."""
    down = resample_poly(wav, 1, 2)
    up = resample_poly(down, 2, 1)[: len(wav)].astype(np.float32)
    snr_db = rng.uniform(10.0, 22.0)
    sig_pow = float(np.mean(up**2)) + 1e-9
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
        0.0, math.sqrt(noise_pow), size=len(up)
    ).astype(np.float32)
    return np.clip(up + noise, -0.98, 0.98)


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


def format_ls_text(text: str) -> str:
    t = " ".join(text.strip().split()).lower()
    return t[0].upper() + t[1:] if t else t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Stage 1A English ASR + Emotion dataset.")
    parser.add_argument("--out-dir", default=REPO_ROOT / "data" / "stage1a_en", type=Path)
    parser.add_argument("--cleanup-hf-cache", action="store_true", help="Delete downloaded parquet cache after extraction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(42)
    out_dir: Path = args.out_dir
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    train_records: list[dict] = []
    eval_records: list[dict] = []

    # ------------------------------------------------------------------
    # 1. LibriSpeech train.clean.100 (all 14 shards) + test.clean + test.other
    # ------------------------------------------------------------------
    print("\n[1/4] Processing LibriSpeech train.clean.100 (14 shards)...")
    ls_shards = list_parquet_shards("openslr/librispeech_asr", "all", "train.clean.100")
    for s_idx, rel in enumerate(ls_shards):
        pq_path = download_shard("openslr/librispeech_asr", rel)
        tbl = pq.read_table(pq_path, columns=["id", "audio", "text"])
        for i in tqdm(range(tbl.num_rows), desc=f"LS clean-100 [{s_idx + 1}/{len(ls_shards)}]", leave=False):
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            is_tele = rng.random() < 0.25
            if is_tele:
                wav = apply_telephony_aug(wav, rng)
            rec_id = f"ls_{tbl['id'][i].as_py()}"
            out_flac = audio_dir / "librispeech" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            text = format_ls_text(tbl["text"][i].as_py())
            if not text:
                continue
            train_records.append(
                {
                    "id": rec_id,
                    "source": "librispeech",
                    "task": "asr",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "telephony_aug": is_tele,
                    "transcript": text,
                    "emotion": "neutral",
                    "style": "read",
                    "prompt": ASR_PROMPT,
                    "target": text,
                }
            )
    print(f"      LibriSpeech train collected: {sum(1 for r in train_records if r['source'] == 'librispeech')}")

    for ev_split, src_tag, limit in [("test.clean", "librispeech_clean", 100), ("test.other", "librispeech_other", 100)]:
        ev_shards = list_parquet_shards("openslr/librispeech_asr", "all", ev_split)
        pq_path = download_shard("openslr/librispeech_asr", ev_shards[0])
        tbl = pq.read_table(pq_path, columns=["id", "audio", "text"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= limit:
                break
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            rec_id = f"{src_tag}_{tbl['id'][i].as_py()}"
            out_flac = audio_dir / src_tag / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            text = format_ls_text(tbl["text"][i].as_py())
            eval_records.append(
                {
                    "id": rec_id,
                    "source": src_tag,
                    "task": "asr",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "transcript": text,
                    "emotion": "neutral",
                    "style": "read",
                    "prompt": ASR_PROMPT,
                    "target": text,
                }
            )
            cnt += 1

    # ------------------------------------------------------------------
    # 2. Meta Expresso (all 12 shards; hold out 100 clips for eval)
    # ------------------------------------------------------------------
    print("\n[2/4] Processing Meta Expresso read/train (12 shards)...")
    exp_shards = list_parquet_shards("ylacombe/expresso", "read", "train")
    exp_all = []
    for s_idx, rel in enumerate(exp_shards):
        pq_path = download_shard("ylacombe/expresso", rel)
        tbl = pq.read_table(pq_path, columns=["id", "audio", "text", "style"])
        for i in tqdm(range(tbl.num_rows), desc=f"Expresso [{s_idx + 1}/{len(exp_shards)}]", leave=False):
            text = (tbl["text"][i].as_py() or "").strip()
            style = (tbl["style"][i].as_py() or "default").strip().lower()
            if not text:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            rec_id = f"exp_{tbl['id'][i].as_py()}"
            out_flac = audio_dir / "expresso" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            emo = CANONICAL_EMOTION.get(style, style)
            tag = f'<user_state emotion="{emo}" style="{style}" lang="en" />'
            exp_all.append(
                {
                    "id": rec_id,
                    "source": "expresso",
                    "task": "emotion_asr",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "transcript": text,
                    "emotion": emo,
                    "style": style,
                    "prompt": EMO_PROMPT,
                    "target": f"{tag}\n{text}",
                }
            )
    rng.shuffle(exp_all)
    eval_records.extend(exp_all[:100])
    train_records.extend(exp_all[100:])
    print(f"      Expresso collected: {len(exp_all) - 100} train, 100 eval")

    # ------------------------------------------------------------------
    # 3. RAVDESS (Actors 1-20 train, Actors 21-24 unseen-speaker eval)
    # ------------------------------------------------------------------
    print("\n[3/4] Processing RAVDESS (xbgoose/ravdess)...")
    rav_shards = list_parquet_shards("xbgoose/ravdess", "default", "train")
    rav_tr, rav_ev = [], []
    global_idx = 0
    for rel in rav_shards:
        pq_path = download_shard("xbgoose/ravdess", rel)
        tbl = pq.read_table(
            pq_path,
            columns=["audio", "emotion", "emotional_intensity", "statement", "actor", "vocal_channel"],
        )
        for i in range(tbl.num_rows):
            global_idx += 1
            if (tbl["vocal_channel"][i].as_py() or "").lower() != "speech":
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            actor = int(tbl["actor"][i].as_py())
            raw_emo = (tbl["emotion"][i].as_py() or "neutral").strip().lower()
            emo = CANONICAL_EMOTION.get(raw_emo, raw_emo)
            intensity = (tbl["emotional_intensity"][i].as_py() or "normal").strip().lower()
            stmt = (tbl["statement"][i].as_py() or "").strip()
            if not stmt.endswith("."):
                stmt += "."
            rec_id = f"rav_a{actor:02d}_{emo}_{intensity}_{global_idx:04d}"
            out_flac = audio_dir / "ravdess" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            tag = f'<user_state emotion="{emo}" style="{intensity}" lang="en" />'
            rec = {
                "id": rec_id,
                "source": "ravdess",
                "task": "emotion_asr",
                "audio_path": str(out_flac),
                "duration_s": dur,
                "actor": actor,
                "transcript": stmt,
                "emotion": emo,
                "style": intensity,
                "prompt": EMO_PROMPT,
                "target": f"{tag}\n{stmt}",
            }
            if actor <= 20:
                rav_tr.append(rec)
            else:
                rav_ev.append(rec)
    train_records.extend(rav_tr)
    eval_records.extend(rav_ev)
    print(f"      RAVDESS collected: {len(rav_tr)} train (Actors 1-20), {len(rav_ev)} unseen-speaker eval (Actors 21-24)")

    # ------------------------------------------------------------------
    # 4. CREMA-D (91 speakers; Actors <= 1080 train, Actors > 1080 unseen-speaker eval)
    # ------------------------------------------------------------------
    print("\n[4/4] Processing CREMA-D (cfahlgren1/crema-d, 4 shards)...")
    crema_shards = list_parquet_shards("cfahlgren1/crema-d", "default", "train")
    crema_tr, crema_ev = [], []
    c_idx = 0
    for s_idx, rel in enumerate(crema_shards):
        pq_path = download_shard("cfahlgren1/crema-d", rel)
        tbl = pq.read_table(
            pq_path,
            columns=["audio", "actor_id", "sentence", "emotion_intensity", "label"],
        )
        for i in tqdm(range(tbl.num_rows), desc=f"CREMA-D [{s_idx + 1}/{len(crema_shards)}]", leave=False):
            c_idx += 1
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            actor_num = int(tbl["actor_id"][i].as_py())
            lbl_idx = int(tbl["label"][i].as_py())
            emo = CREMA_LABELS[lbl_idx]
            intensity = (tbl["emotion_intensity"][i].as_py() or "unspecified").strip().lower()
            if intensity == "unspecified":
                intensity = "normal"
            sent = (tbl["sentence"][i].as_py() or "").strip()
            if sent and not sent.endswith((".", "?", "!")):
                sent += "."
            rec_id = f"crema_a{actor_num}_{emo}_{c_idx:05d}"
            out_flac = audio_dir / "crema_d" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            tag = f'<user_state emotion="{emo}" style="{intensity}" lang="en" />'
            rec = {
                "id": rec_id,
                "source": "crema_d",
                "task": "emotion_asr",
                "audio_path": str(out_flac),
                "duration_s": dur,
                "actor": actor_num,
                "transcript": sent,
                "emotion": emo,
                "style": intensity,
                "prompt": EMO_PROMPT,
                "target": f"{tag}\n{sent}",
            }
            if actor_num <= 1080:
                crema_tr.append(rec)
            else:
                crema_ev.append(rec)
    rng.shuffle(crema_ev)
    train_records.extend(crema_tr)
    eval_records.extend(crema_ev[:120])
    print(f"      CREMA-D collected: {len(crema_tr)} train (80 actors), 120 unseen-speaker eval (11 actors)")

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
    print("\n=== Stage 1A Dataset Ready ===")
    print(f"Train: {len(train_records)} clips ({tot_hrs:.1f} hours) -> {train_jsonl}")
    print(f"Eval:  {len(eval_records)} clips -> {eval_jsonl}")
    print(f"Train breakdown: {by_src}")


if __name__ == "__main__":
    main()
