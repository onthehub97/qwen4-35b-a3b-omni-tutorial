#!/usr/bin/env python3
"""
Shard-selective extractor for the Qwen3-Omni (or Qwen3-ASR) AuT audio encoder.

Works with either MLX (Apple Silicon, no PyTorch needed) or PyTorch + safetensors.
Reads model.safetensors.index.json and downloads ONLY the 1-2 shards containing
the audio tower weights, then saves a standalone ~1.24 GB BF16 checkpoint.

Usage:
    "${MLX_PYTHON:-omlx-cluster-python}" scripts/extract_aut_encoder.py \
        --repo Qwen/Qwen3-Omni-30B-A3B-Instruct \
        --out-dir checkpoints/aut_encoder \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download

try:
    import mlx.core as mx
    BACKEND = "mlx"
except ImportError:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    BACKEND = "torch"


CANDIDATE_PREFIXES = (
    "thinker.audio_tower.",
    "audio_tower.",
    "audio_encoder.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract standalone AuT audio encoder weights.")
    parser.add_argument(
        "--repo",
        default="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        help="Hugging Face model repo ID.",
    )
    parser.add_argument(
        "--out-dir",
        default="checkpoints/aut_encoder",
        help="Directory to write standalone audio encoder weights and configs.",
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32", "keep"],
        default="bfloat16",
        help="Target dtype for saved weights.",
    )
    parser.add_argument("--revision", default=None, help="Optional HF git revision.")
    return parser.parse_args()


def extract_audio_config(full_config: dict) -> dict:
    if "thinker_config" in full_config and "audio_config" in full_config["thinker_config"]:
        return full_config["thinker_config"]["audio_config"]
    if "audio_config" in full_config:
        return full_config["audio_config"]
    raise KeyError(
        "Could not locate `audio_config` or `thinker_config.audio_config` in config.json. "
        f"Top-level keys: {list(full_config.keys())}"
    )


def detect_prefix(weight_map: dict[str, str]) -> str:
    for prefix in CANDIDATE_PREFIXES:
        if any(k.startswith(prefix) for k in weight_map):
            return prefix
    sample_keys = sorted(weight_map.keys())[:25]
    raise KeyError(f"No audio tower prefix matched {CANDIDATE_PREFIXES}. Sample keys: {sample_keys}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Fetching config.json from {args.repo} (backend={BACKEND})...")
    cfg_path = hf_hub_download(args.repo, filename="config.json", revision=args.revision)
    full_config = json.loads(Path(cfg_path).read_text())
    audio_config = extract_audio_config(full_config)
    (out_dir / "audio_config.json").write_text(json.dumps(audio_config, indent=2))
    print(
        "      Extracted audio_config.json "
        f"(d_model={audio_config.get('d_model') or audio_config.get('hidden_size')}, "
        f"output_dim={audio_config.get('output_dim')}, "
        f"layers={audio_config.get('encoder_layers') or audio_config.get('num_hidden_layers')})"
    )

    try:
        preproc_path = hf_hub_download(
            args.repo, filename="preprocessor_config.json", revision=args.revision
        )
        (out_dir / "preprocessor_config.json").write_text(Path(preproc_path).read_text())
        print("      Saved preprocessor_config.json")
    except Exception:
        print("      Note: preprocessor_config.json not found in repo (skipping).")

    print(f"[2/4] Inspecting safetensors index from {args.repo}...")
    try:
        index_path = hf_hub_download(
            args.repo, filename="model.safetensors.index.json", revision=args.revision
        )
        index_data = json.loads(Path(index_path).read_text())
        weight_map: dict[str, str] = index_data["weight_map"]
        prefix = detect_prefix(weight_map)
        audio_keys = {k: v for k, v in weight_map.items() if k.startswith(prefix)}
        needed_shards = sorted(set(audio_keys.values()))
        print(f"      Matched prefix '{prefix}' -> {len(audio_keys)} tensors across {len(needed_shards)} shard(s):")
        for shard in needed_shards:
            print(f"        - {shard}")
    except Exception as exc:
        print(f"      No sharded index found ({exc}); falling back to single model.safetensors...")
        needed_shards = ["model.safetensors"]
        prefix = None

    print("[3/4] Downloading only required shard(s) and extracting tensors...")
    extracted = {}
    total_params = 0

    if BACKEND == "mlx":
        mlx_dtypes = {
            "bfloat16": mx.bfloat16,
            "float16": mx.float16,
            "float32": mx.float32,
        }
        for shard_name in needed_shards:
            shard_path = hf_hub_download(args.repo, filename=shard_name, revision=args.revision)
            weights = mx.load(shard_path)
            if prefix is None:
                prefix = detect_prefix({k: shard_name for k in weights})
            for key, arr in weights.items():
                if key.startswith(prefix):
                    clean_key = key[len(prefix):]
                    if args.dtype != "keep" and mx.issubdtype(arr.dtype, mx.floating):
                        arr = arr.astype(mlx_dtypes[args.dtype])
                    extracted[clean_key] = arr
                    total_params += arr.size
        out_weights = out_dir / "aut_encoder.safetensors"
        print(f"[4/4] Saving {len(extracted)} tensors ({total_params / 1e6:.2f}M params) to {out_weights}...")
        mx.save_safetensors(str(out_weights), extracted)
    else:
        torch_dtypes = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        for shard_name in needed_shards:
            shard_path = hf_hub_download(args.repo, filename=shard_name, revision=args.revision)
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                keys_in_shard = list(f.keys())
                if prefix is None:
                    prefix = detect_prefix({k: shard_name for k in keys_in_shard})
                for key in keys_in_shard:
                    if key.startswith(prefix):
                        clean_key = key[len(prefix):]
                        t = f.get_tensor(key)
                        if args.dtype != "keep" and t.is_floating_point():
                            t = t.to(torch_dtypes[args.dtype])
                        extracted[clean_key] = t.contiguous()
                        total_params += t.numel()
        out_weights = out_dir / "aut_encoder.safetensors"
        print(f"[4/4] Saving {len(extracted)} tensors ({total_params / 1e6:.2f}M params) to {out_weights}...")
        save_file(extracted, str(out_weights))

    manifest = {
        "source_repo": args.repo,
        "revision": args.revision,
        "backend": BACKEND,
        "matched_prefix": prefix,
        "dtype": args.dtype,
        "num_tensors": len(extracted),
        "num_params": total_params,
        "size_mb": round(out_weights.stat().st_size / (1024 * 1024), 2),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_keys": sorted(extracted.keys())[:15],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done! Standalone AuT encoder saved ({manifest['size_mb']} MB) in {out_dir}")


if __name__ == "__main__":
    main()
