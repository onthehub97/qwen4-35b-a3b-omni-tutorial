#!/usr/bin/env python3
"""
Precompute frozen Qwen3-Omni AuT audio embeddings (T, 2048) BF16 into compact
SHARDED safetensors files (1,000 clips per shard) to avoid tens of thousands of
tiny files on disk and keep training I/O nearly instant via LRU shard caching.

Resumable: already-completed shards are skipped cleanly on restart.

Usage:
    "${MLX_PYTHON:-omlx-cluster-python}" -u scripts/precompute_aut_shards.py \
        --data-dir data/stage1a_en \
        --shard-size 1000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src.mlx_aut_encoder import AuTMelExtractor, load_aut_encoder_mlx, load_wav_16k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute sharded AuT embeddings in MLX.")
    parser.add_argument("--data-dir", default=REPO_ROOT / "data" / "stage1a_en", type=Path)
    parser.add_argument("--aut-dir", default=REPO_ROOT / "checkpoints" / "aut_encoder", type=Path)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    return parser.parse_args()


def encode_split(
    split: str,
    jsonl_path: Path,
    shard_dir: Path,
    encoder,
    mel_ext: AuTMelExtractor,
    shard_size: int,
    max_seconds: float,
) -> None:
    if not jsonl_path.exists():
        return
    records = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
    num_shards = (len(records) + shard_size - 1) // shard_size
    out_records: list[dict] = []
    t0 = time.perf_counter()

    for s_idx in range(num_shards):
        chunk = records[s_idx * shard_size : (s_idx + 1) * shard_size]
        shard_path = shard_dir / f"{split}_aut_{s_idx:04d}.safetensors"
        meta_path = shard_dir / f"{split}_aut_{s_idx:04d}.meta.json"

        if shard_path.exists() and meta_path.exists():
            lengths = json.loads(meta_path.read_text())
            for rec in chunk:
                rec["feat_shard"] = str(shard_path)
                rec["feat_key"] = rec["id"]
                rec["num_audio_tokens"] = int(lengths[rec["id"]])
                out_records.append(rec)
            continue

        tensors: dict[str, mx.array] = {}
        lengths: dict[str, int] = {}
        for rec in tqdm(chunk, desc=f"AuT {split} shard {s_idx + 1}/{num_shards}", leave=False):
            wav = load_wav_16k(rec["audio_path"])
            mel, mask = mel_ext.extract(wav, max_seconds=max_seconds, dtype=mx.bfloat16)
            emb = encoder(mel, mask).astype(mx.bfloat16)
            mx.eval(emb)
            tensors[rec["id"]] = emb
            n_frames = int(emb.shape[0])
            lengths[rec["id"]] = n_frames
            rec["feat_shard"] = str(shard_path)
            rec["feat_key"] = rec["id"]
            rec["num_audio_tokens"] = n_frames
            out_records.append(rec)

        mx.save_safetensors(str(shard_path), tensors)
        meta_path.write_text(json.dumps(lengths))
        del tensors
        mx.clear_cache()

        elapsed = time.perf_counter() - t0
        done = len(out_records)
        rate = done / max(1e-3, elapsed)
        eta_min = (len(records) - done) / max(1e-3, rate) / 60.0
        print(
            f"[{split}] Saved shard {s_idx + 1}/{num_shards} ({done}/{len(records)} clips) | "
            f"{rate:.1f} clips/s | ETA {eta_min:.1f} min"
        )

    out_jsonl = jsonl_path.with_name(jsonl_path.stem + "_aut.jsonl")
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Finished {split}: {len(out_records)} clips in {(time.perf_counter() - t0) / 60.0:.1f} min -> {out_jsonl}")


def main() -> None:
    args = parse_args()
    shard_dir = args.data_dir / "aut_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    print("Loading standalone MLX Qwen3-Omni AuT encoder...")
    encoder = load_aut_encoder_mlx(args.aut_dir, dtype=mx.bfloat16, freeze=True)
    mel_ext = AuTMelExtractor(args.aut_dir)

    for split in ("train", "eval"):
        encode_split(
            split,
            args.data_dir / f"{split}.jsonl",
            shard_dir,
            encoder,
            mel_ext,
            args.shard_size,
            args.max_seconds,
        )


if __name__ == "__main__":
    main()
