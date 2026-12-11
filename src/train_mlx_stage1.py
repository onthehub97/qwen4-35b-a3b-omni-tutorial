#!/usr/bin/env python3
"""
Stage 1 (1A & 1B) MLX Projector Trainer for Qwen4-35B-A3B-Omni.

Features:
  - Length-bucketed micro-batching (`--micro-batch 4`, exact parity vs bs=1
    with right-padding mask -> ~2x speedup).
  - Supports sharded AuT feature files (`feat_shard` + `feat_key` with LRU cache)
    and per-clip `feat_path`.
  - Exact resumable checkpointing (`--auto-resume`):
      * Atomically saves `latest/` every `--save-latest-every` steps (default 25)
        and immediately on `SIGINT` (Ctrl+C) / `SIGTERM`.
      * Saves `projector.safetensors`, `optimizer.safetensors` (exact AdamW m/v
        moments + step), `trainer_state.json` (epoch, opt_step, batch_idx, best_eval),
        and `projector_config.json`.
      * Uses deterministic per-epoch batch shuffling (`seed + epoch * 100003`) so
        resuming skips already-seen batches with zero repeated or skipped clips.
  - Pure differentiable MLX autograd hooks (`disable_vendor_fused_kernels`, `lm.train()`,
    `StopGradWrapper` on QSA indexers & PLE embeddings, `mx.checkpoint`, bounded
    Metal cache limit, and explicit `<|endoftext|>` PLE masking on audio positions).

Usage (auto-resumes cleanly if stopped and restarted anytime):
    "${MLX_PYTHON:-omlx-cluster-python}" -u src/train_mlx_stage1.py \
        --train-jsonl data/stage1a_en/train_aut.jsonl \
        --eval-jsonl  data/stage1a_en/eval_aut.jsonl \
        --out-dir     checkpoints/stage1a_en \
        --auto-resume \
        --epochs 1 --micro-batch 4 --grad-accum 4 --lr 4e-4
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import signal
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten


class SwiGLUAudioProjector(nn.Module):
    """SwiGLU bridge from AuT output_dim (2048) -> Qwen4 hidden_size (2048)."""

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 3072, out_dim: int = 2048) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=False)
        self.down_proj.weight = self.down_proj.weight * 0.1

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class StopGradWrapper(nn.Module):
    """Wraps discrete indexers / frozen shard lookups so autograd never traces inside them."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner" or "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def select(self, x: mx.array, *args, **kwargs):
        return self["inner"].select(mx.stop_gradient(x), *args, **kwargs)

    def build_mask(self, selection):
        mask = self["inner"].build_mask(selection)
        return mx.stop_gradient(mask) if isinstance(mask, mx.array) else mask

    def __call__(self, x: mx.array, *args, **kwargs):
        out = self["inner"](mx.stop_gradient(x), *args, **kwargs)
        return mx.stop_gradient(out) if isinstance(out, mx.array) else out


class CheckpointedDecoderLayer(nn.Module):
    """Wraps a Qwen4ExpDecoderLayer with mx.checkpoint for low activation footprint."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self._ckpt = mx.checkpoint(
            lambda h, inp, m, pids: inner(h, inp, mask=m, cache=None, position_ids=pids)
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ("inner", "_ckpt") or "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def __call__(self, h, inp, mask=None, cache=None, position_ids=None, **kwargs):
        return self._ckpt(h, inp, mask, position_ids)


class ShardedFeatureLoader:
    """Fast LRU-cached loader supporting sharded safetensors or single-clip files."""

    def __init__(self, max_open_shards: int = 4) -> None:
        self.max_open_shards = max_open_shards
        self._cache: OrderedDict[str, dict[str, mx.array]] = OrderedDict()

    def load(self, rec: dict[str, Any]) -> mx.array:
        if "feat_shard" in rec and "feat_key" in rec:
            shard_path = rec["feat_shard"]
            if shard_path in self._cache:
                self._cache.move_to_end(shard_path)
                shard = self._cache[shard_path]
            else:
                shard = mx.load(shard_path)
                self._cache[shard_path] = shard
                if len(self._cache) > self.max_open_shards:
                    self._cache.popitem(last=False)
            arr = shard[rec["feat_key"]].astype(mx.bfloat16)
            mx.eval(arr)
            return arr
        arr = mx.load(rec["feat_path"])["audio_emb"].astype(mx.bfloat16)
        mx.eval(arr)
        return arr


def disable_vendor_fused_kernels() -> None:
    """Disable oMLX custom Metal inference kernels so pure differentiable MLX ops run."""
    from mlx_vlm.models import rope_utils
    from mlx_vlm.models.qwen4_exp import attn_fused, hc_fused, hc_projection, language as L

    rope_utils._has_mrope_apply_selector = lambda style: False
    hc_fused.write_enabled = lambda: False
    hc_fused.compatible = lambda *a, **kw: False
    hc_fused.prefill_compatible = lambda *a, **kw: False
    hc_fused.dense_compatible = lambda *a, **kw: False
    attn_fused.MAX_ROWS = 0
    attn_fused.ready = lambda *a, **kw: False
    attn_fused.prep_ready = lambda *a, **kw: False
    attn_fused.row_plan = lambda *a, **kw: None
    L._depthwise_conv1d = lambda conv, x: conv(x)
    for fn_name in ("enabled", "compatible", "compatible_projections", "can_project", "ready"):
        if hasattr(hc_projection, fn_name):
            setattr(hc_projection, fn_name, lambda *a, **kw: False)
    for mod_name in ("hc_prefill_nax", "qsa_fast", "qsa_nax"):
        try:
            mod = __import__(f"mlx_vlm.models.qwen4_exp.{mod_name}", fromlist=["*"])
            for fn_name in ("enabled", "compatible", "prefill_compatible", "ready", "available"):
                if hasattr(mod, fn_name):
                    setattr(mod, fn_name, lambda *a, **kw: False)
        except Exception:
            pass


def load_qwen4_for_mlx_training(model_path: str | Path, grad_checkpoint: bool = True):
    """Load frozen quantized Qwen4-35B-A3B + tokenizer configured for MLX autograd."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    disable_vendor_fused_kernels()

    from mlx_vlm import load
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    print(f"Loading Qwen4 backbone from {model_path}...")
    model, _ = load(str(model_path))
    lm = model.language_model
    if hasattr(model, "vision_tower"):
        del model.vision_tower
    del model
    mx.clear_cache()

    lm.freeze()
    lm.train()
    mx.eval(lm.parameters())

    for layer in lm.model.layers:
        attn = getattr(layer, "self_attn", None)
        indexer = getattr(attn, "indexer", None)
        if indexer is not None and not isinstance(indexer, StopGradWrapper):
            attn.indexer = StopGradWrapper(indexer)
        ple = layer["ple"] if "ple" in layer else None
        if ple is not None and "ple_embedding" in ple and not isinstance(ple["ple_embedding"], StopGradWrapper):
            ple.ple_embedding = StopGradWrapper(ple["ple_embedding"])

    if grad_checkpoint:
        lm.model.layers = [CheckpointedDecoderLayer(layer) for layer in lm.model.layers]

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    tc = lm.args
    eos_ple_id = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else int(tc.eos_token_id)
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={mx.get_active_memory() / 1024**3:.2f} GiB | "
        f"hidden={tc.hidden_size} | ple_eos_id={eos_ple_id}"
    )
    return lm, tokenizer, int(tc.hidden_size), eos_ple_id


def tokenize_example(tokenizer, rec: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    prefix_str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    mid_str = f"<|audio_end|>\n{rec['prompt']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    target_str = f"{rec['target']}<|im_end|>"

    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    mid_ids = tokenizer.encode(mid_str, add_special_tokens=False)
    target_ids = tokenizer.encode(target_str, add_special_tokens=False)
    return prefix_ids, mid_ids, target_ids


def build_length_bucketed_batches(
    records: list[dict[str, Any]],
    tok_list: list[tuple[list[int], list[int], list[int]]],
    micro_batch: int,
    epoch_seed: int,
    mega_bucket: int = 512,
) -> list[list[int]]:
    """Deterministically group similarly-sized sequences into micro-batches for a given epoch."""
    rng = random.Random(epoch_seed)
    indices = list(range(len(records)))
    batches: list[list[int]] = []
    for start in range(0, len(indices), mega_bucket):
        chunk = indices[start : start + mega_bucket]
        chunk.sort(
            key=lambda i: int(records[i].get("num_audio_tokens", 100))
            + len(tok_list[i][0])
            + len(tok_list[i][1])
            + len(tok_list[i][2])
        )
        chunk_batches = [chunk[j : j + micro_batch] for j in range(0, len(chunk), micro_batch)]
        rng.shuffle(chunk_batches)
        batches.extend(chunk_batches)
    block_size = max(1, mega_bucket // micro_batch)
    blocks = [batches[k : k + block_size] for k in range(0, len(batches), block_size)]
    rng.shuffle(blocks)
    return [b for blk in blocks for b in blk]


def clip_grad_norm(grads: dict, max_norm: float) -> tuple[dict, float]:
    flat = [g for _, g in tree_flatten(grads)]
    total_norm_sq = sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat)
    total_norm = mx.sqrt(total_norm_sq)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (total_norm + 1e-6))
    clipped = tree_map(lambda g: (g * scale).astype(g.dtype), grads)
    return clipped, float(total_norm.item())


def save_checkpoint(
    out_dir: Path,
    projector: SwiGLUAudioProjector,
    optimizer: optim.Optimizer | None,
    meta: dict[str, Any],
    trainer_state: dict[str, Any] | None = None,
) -> None:
    """Atomically save projector weights, optional AdamW optimizer state, and trainer state."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    proj_weights = {k: v for k, v in tree_flatten(projector.parameters())}
    mx.save_safetensors(str(tmp_dir / "projector.safetensors"), proj_weights)
    (tmp_dir / "projector_config.json").write_text(json.dumps(meta, indent=2))

    if optimizer is not None and optimizer.state:
        opt_flat = {k: v for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)}
        if opt_flat:
            mx.save_safetensors(str(tmp_dir / "optimizer.safetensors"), opt_flat)

    if trainer_state is not None:
        (tmp_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2))

    # Atomic swap
    backup_dir = None
    if out_dir.exists():
        backup_dir = out_dir.parent / f".{out_dir.name}.old.{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        out_dir.rename(backup_dir)
    tmp_dir.rename(out_dir)
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def try_load_resume_state(
    args: argparse.Namespace,
    projector: SwiGLUAudioProjector,
    optimizer: optim.Optimizer,
) -> dict[str, Any]:
    """
    Resolve and restore checkpoint state.
    Priority:
      1. --resume pointing to a checkpoint directory (full state restore)
      2. --auto-resume -> checks <out-dir>/latest, then <out-dir>/best
      3. --init-from (or --resume pointing to a .safetensors file) -> weights-only warm start
    """
    state = {
        "start_epoch": 1,
        "start_batch_idx": 0,
        "opt_step": 0,
        "best_eval": float("inf"),
        "resumed_full": False,
    }

    ckpt_dir: Path | None = None
    if args.resume is not None and args.resume.is_dir():
        ckpt_dir = args.resume
    elif args.auto_resume:
        for cand in (args.out_dir / "latest", args.out_dir / "best"):
            if (cand / "projector.safetensors").exists():
                ckpt_dir = cand
                break

    if ckpt_dir is not None and (ckpt_dir / "projector.safetensors").exists():
        projector.load_weights(list(mx.load(str(ckpt_dir / "projector.safetensors")).items()), strict=True)
        print(f"[RESUME] Loaded projector weights from {ckpt_dir / 'projector.safetensors'}")

        opt_file = ckpt_dir / "optimizer.safetensors"
        if opt_file.exists():
            optimizer.state = tree_unflatten(list(mx.load(str(opt_file)).items()))
            print(f"[RESUME] Restored AdamW optimizer state from {opt_file}")

        ts_file = ckpt_dir / "trainer_state.json"
        cfg_file = ckpt_dir / "projector_config.json"
        if ts_file.exists():
            ts = json.loads(ts_file.read_text())
            state["start_epoch"] = int(ts.get("epoch", 1))
            state["start_batch_idx"] = int(ts.get("batch_idx_in_epoch", 0))
            state["opt_step"] = int(ts.get("opt_step", 0))
            state["best_eval"] = float(ts.get("best_eval", float("inf")))
            state["resumed_full"] = True
            print(
                f"[RESUME] Exact trainer state restored: epoch={state['start_epoch']}, "
                f"batch_idx={state['start_batch_idx']}, opt_step={state['opt_step']}, "
                f"best_eval={state['best_eval']:.4f}"
            )
        elif cfg_file.exists():
            cfg = json.loads(cfg_file.read_text())
            opt_step = int(cfg.get("opt_step", 0))
            state["opt_step"] = opt_step
            state["start_epoch"] = 1
            state["start_batch_idx"] = opt_step * args.grad_accum
            if "eval_loss" in cfg:
                state["best_eval"] = float(cfg["eval_loss"])
            state["resumed_full"] = True
            print(
                f"[RESUME] Checkpoint detected ({ckpt_dir.name}): resuming at "
                f"opt_step={opt_step} (skipping first {state['start_batch_idx']} micro-batches), "
                f"best_eval={state['best_eval']:.4f} (fresh AdamW moments)"
            )
        return state

    # Weights-only warm start (fresh opt_step=0)
    init_weights: Path | None = None
    if args.init_from is not None and args.init_from.exists():
        init_weights = args.init_from
    elif args.resume is not None and args.resume.is_file():
        init_weights = args.resume

    if init_weights is not None:
        projector.load_weights(list(mx.load(str(init_weights)).items()), strict=True)
        print(f"[INIT] Warm-started projector weights from {init_weights} (fresh opt_step=0)")

    return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLX SwiGLU audio projector on Qwen4-35B-A3B (resumable).")
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN4_BACKBONE_PATH", "mlx-community/Qwen4-35B-A3B-oQ8e-mtp"),
        help="Local snapshot directory or Hugging Face repo ID for frozen Qwen4 backbone.",
    )
    parser.add_argument("--train-jsonl", required=True, type=Path)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from <out-dir>/latest (or <out-dir>/best) if present.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint directory (full resume) or .safetensors file (weights-only warm start).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Weights-only warm start (.safetensors) when starting a fresh run.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro-batch", type=int, default=4, help="Sequences per Metal forward+backward pass.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Micro-batches per opt step (eff batch = mb * ga).")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--proj-hidden", type=int, default=3072)
    parser.add_argument("--eval-every", type=int, default=150, help="Run eval every N optimizer steps.")
    parser.add_argument("--eval-samples", type=int, default=100, help="Balanced eval clips per periodic check.")
    parser.add_argument("--save-latest-every", type=int, default=25, help="Atomically update latest/ every N opt steps.")
    parser.add_argument("--save-every", type=int, default=300, help="Save numbered checkpoint every N opt steps.")
    parser.add_argument("--log-every", type=int, default=10, help="Print training metrics every N opt steps.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Graceful interrupt handler so Ctrl+C / SIGTERM saves latest/ before exiting
    stop_requested = {"flag": False}

    def _handle_stop(signum, _frame):
        if not stop_requested["flag"]:
            print(f"\n[SIGNAL {signum}] Graceful stop requested — will save latest/ checkpoint after current step...")
            stop_requested["flag"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    train_records = [json.loads(l) for l in args.train_jsonl.read_text().splitlines() if l.strip()]
    eval_records = (
        [json.loads(l) for l in args.eval_jsonl.read_text().splitlines() if l.strip()]
        if args.eval_jsonl and args.eval_jsonl.exists()
        else []
    )
    print(f"Loaded {len(train_records)} train clips, {len(eval_records)} eval clips.")

    # Cap MLX Metal free-buffer cache so varying sequence lengths never bloat unified memory into macOS swap
    mx.set_cache_limit(1024**3)

    feat_loader = ShardedFeatureLoader(max_open_shards=2)
    lm, tokenizer, hidden_size, eos_ple_id = load_qwen4_for_mlx_training(args.model_path, grad_checkpoint=True)

    print("Pre-tokenizing prompts and targets...")
    train_tok = [tokenize_example(tokenizer, r) for r in train_records]
    eval_tok = [tokenize_example(tokenizer, r) for r in eval_records]

    first_feat = feat_loader.load(train_records[0])
    audio_dim = int(first_feat.shape[-1])
    print(f"Detected AuT audio_dim={audio_dim} -> SwiGLU({audio_dim} -> {args.proj_hidden} -> {hidden_size})")

    projector = SwiGLUAudioProjector(audio_dim, args.proj_hidden, hidden_size)
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    resume_state = try_load_resume_state(args, projector, optimizer)
    mx.eval(projector.parameters())
    n_proj_params = sum(v.size for _, v in tree_flatten(projector.parameters()))
    print(f"Trainable projector params: {n_proj_params / 1e6:.2f}M")

    sample_batches = build_length_bucketed_batches(
        train_records, train_tok, args.micro_batch, epoch_seed=args.seed + 100003
    )
    batches_per_epoch = len(sample_batches)
    total_opt_steps = max(1, (batches_per_epoch * args.epochs) // args.grad_accum)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def collate_micro_batch(
        indices: list[int],
        records: list[dict[str, Any]],
        toks: list[tuple[list[int], list[int], list[int]]],
    ):
        raw_auds = []
        seq_lens = []
        item_meta = []

        for idx in indices:
            aud = feat_loader.load(records[idx])
            p_ids, m_ids, t_ids = toks[idx]
            n_aud = int(aud.shape[0])
            tot = len(p_ids) + n_aud + len(m_ids) + len(t_ids)
            raw_auds.append(aud)
            seq_lens.append(tot)
            item_meta.append((p_ids, m_ids, t_ids, n_aud, tot))

        max_len = max(seq_lens)
        max_aud = max(m[3] for m in item_meta)

        padded_auds = []
        for aud in raw_auds:
            pad_a = max_aud - int(aud.shape[0])
            if pad_a > 0:
                aud = mx.concatenate([aud, mx.zeros((pad_a, audio_dim), dtype=mx.bfloat16)], axis=0)
            padded_auds.append(aud)
        aud_batch = mx.stack(padded_auds, axis=0)

        ple_rows = []
        mask_rows = []
        target_rows = []
        loss_mask_rows = []
        embed_id_rows = []
        audio_starts = []
        audio_lens = []

        for p_ids, m_ids, t_ids, n_aud, tot in item_meta:
            pad_l = max_len - tot
            p_len = len(p_ids)
            m_len = len(m_ids)

            row_ids = p_ids + [eos_ple_id] * n_aud + m_ids + t_ids + [eos_ple_id] * pad_l
            ple_rows.append(row_ids)
            embed_id_rows.append(row_ids)
            mask_rows.append([True] * tot + [False] * pad_l)

            start_pred = p_len + n_aud + m_len - 1
            t_row = [0] * (max_len - 1)
            lm_row = [0.0] * (max_len - 1)
            for k, tok_id in enumerate(t_ids):
                t_row[start_pred + k] = tok_id
                lm_row[start_pred + k] = 1.0
            target_rows.append(t_row)
            loss_mask_rows.append(lm_row)
            audio_starts.append(p_len)
            audio_lens.append(n_aud)

        return (
            aud_batch,
            mx.array(embed_id_rows, dtype=mx.int32),
            mx.array(ple_rows, dtype=mx.int32),
            mx.array(mask_rows, dtype=mx.bool_),
            mx.array(target_rows, dtype=mx.int32),
            mx.array(loss_mask_rows, dtype=mx.float32),
            audio_starts,
            audio_lens,
        )

    def forward_loss_batch(
        proj: SwiGLUAudioProjector,
        aud_batch: mx.array,
        embed_ids: mx.array,
        ple_ids: mx.array,
        attn_mask: mx.array,
        shift_targets: mx.array,
        loss_mask: mx.array,
        audio_starts: list[int],
        audio_lens: list[int],
    ) -> mx.array:
        proj_aud = proj(aud_batch).astype(mx.bfloat16)
        base_emb = mx.stop_gradient(lm.model.embed_tokens(embed_ids).astype(mx.bfloat16))

        rows = []
        bs, max_len, _ = base_emb.shape
        for b in range(bs):
            s = audio_starts[b]
            n = audio_lens[b]
            row = mx.concatenate(
                [base_emb[b, :s, :], proj_aud[b, :n, :], base_emb[b, s + n :, :]],
                axis=0,
            )
            rows.append(row)
        inputs_embeds = mx.stack(rows, axis=0)

        pos_1d = mx.arange(max_len, dtype=mx.int32)[None, None, :]
        position_ids = mx.tile(pos_1d, (3, bs, 1))

        hidden = lm.model(
            ple_ids,
            inputs_embeds=inputs_embeds,
            mask=attn_mask,
            position_ids=position_ids,
        )

        shift_hidden = hidden[:, :-1, :]
        flat_h = shift_hidden.reshape(-1, hidden_size)
        flat_t = shift_targets.reshape(-1)
        flat_m = loss_mask.reshape(-1)

        active_idx = mx.array([i for i, v in enumerate(flat_m.tolist()) if v > 0.5], dtype=mx.int32)
        sel_h = flat_h[active_idx]
        sel_t = flat_t[active_idx]
        logits = lm.lm_head(sel_h).astype(mx.float32)
        return nn.losses.cross_entropy(logits, sel_t, reduction="mean")

    loss_and_grad = nn.value_and_grad(projector, forward_loss_batch)

    eval_subset: list[int] = []
    if eval_records:
        by_src: dict[str, list[int]] = {}
        for i, r in enumerate(eval_records):
            by_src.setdefault(r.get("source", "all"), []).append(i)
        per_src = max(1, args.eval_samples // max(1, len(by_src)))
        for src in sorted(by_src):
            eval_subset.extend(by_src[src][:per_src])

    def run_eval(step_num: int) -> float:
        if not eval_subset:
            return float("nan")
        losses = []
        for s in range(0, len(eval_subset), args.micro_batch):
            b_idx = eval_subset[s : s + args.micro_batch]
            batch_args = collate_micro_batch(b_idx, eval_records, eval_tok)
            l = forward_loss_batch(projector, *batch_args)
            mx.eval(l)
            losses.append(float(l.item()))
        mx.clear_cache()
        mean_loss = sum(losses) / len(losses)
        print(f"  [EVAL @ opt_step {step_num}] mean_loss={mean_loss:.4f} (n={len(eval_subset)})")
        return mean_loss

    meta_base = {
        "backbone_path": str(args.model_path),
        "audio_dim": audio_dim,
        "proj_hidden": args.proj_hidden,
        "hidden_size": hidden_size,
        "eos_ple_id": eos_ple_id,
    }

    opt_step = resume_state["opt_step"]
    best_eval = resume_state["best_eval"]
    start_epoch = resume_state["start_epoch"]
    start_batch_idx = resume_state["start_batch_idx"]

    if not resume_state["resumed_full"]:
        best_eval = run_eval(0)
    else:
        print(f"Skipping step-0 baseline eval (resumed at opt_step={opt_step}, best_eval={best_eval:.4f}).")

    log_path = args.out_dir / "train_log.jsonl"
    eff_batch = args.micro_batch * args.grad_accum
    steps_done_this_session = 0
    accum_grads = None
    accum_loss = 0.0
    accum_count = 0
    t_opt_start = time.perf_counter()
    t_run_start = time.perf_counter()

    def _make_state(ep: int, next_batch_idx: int) -> dict[str, Any]:
        return {
            "epoch": ep,
            "batch_idx_in_epoch": next_batch_idx,
            "opt_step": opt_step,
            "best_eval": best_eval,
            "seed": args.seed,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
        }

    print(
        f"\n=== Stage 1 MLX Training: ep {start_epoch}..{args.epochs} | step {opt_step}/{total_opt_steps} | "
        f"micro_batch={args.micro_batch} x grad_accum={args.grad_accum} (eff={eff_batch}) | "
        f"auto-saves latest/ every {args.save_latest_every} steps & on Ctrl+C ==="
    )

    for epoch in range(start_epoch, args.epochs + 1):
        batches = build_length_bucketed_batches(
            train_records, train_tok, args.micro_batch, epoch_seed=args.seed + epoch * 100003
        )
        b_start = start_batch_idx if epoch == start_epoch else 0
        if b_start >= len(batches):
            print(f"Epoch {epoch} already completed (batch_idx={b_start} >= {len(batches)}); moving to next epoch.")
            start_batch_idx = 0
            continue

        for b_pos in range(b_start, len(batches)):
            b_idx = batches[b_pos]
            batch_args = collate_micro_batch(b_idx, train_records, train_tok)
            loss, grads = loss_and_grad(projector, *batch_args)
            mx.eval(loss, grads)

            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                print(f"[WARN] Non-finite loss on batch {b_pos}, skipping.")
                continue

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_loss += loss_val
            accum_count += 1

            # Commit optimizer step when grad_accum reached (or on graceful stop with partial grads)
            if accum_count == args.grad_accum or (stop_requested["flag"] and accum_count > 0):
                mean_grads = tree_map(lambda g: g / accum_count, accum_grads)
                clipped_grads, grad_norm = clip_grad_norm(mean_grads, args.max_grad_norm)

                cur_lr = get_lr(opt_step)
                optimizer.learning_rate = cur_lr
                optimizer.update(projector, clipped_grads)
                mx.eval(projector.parameters(), optimizer.state)

                opt_step += 1
                steps_done_this_session += 1
                avg_loss = accum_loss / accum_count
                dt = time.perf_counter() - t_opt_start
                elapsed_min = (time.perf_counter() - t_run_start) / 60.0
                eta_hr = (total_opt_steps - opt_step) * (elapsed_min / max(1, steps_done_this_session)) / 60.0
                peak_gb = mx.get_peak_memory() / 1024**3
                next_b_pos = b_pos + 1

                if opt_step % args.log_every == 0 or steps_done_this_session <= 3:
                    print(
                        f"Ep {epoch}/{args.epochs} | step {opt_step:5d}/{total_opt_steps} | "
                        f"loss={avg_loss:.4f} | gnorm={grad_norm:.3f} | lr={cur_lr:.2e} | "
                        f"{dt:.1f}s/opt ({dt / (args.micro_batch * accum_count):.2f}s/ex) | "
                        f"peak={peak_gb:.1f}GiB | ETA={eta_hr:.2f}h"
                    )
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "batch_idx": next_b_pos,
                                "opt_step": opt_step,
                                "loss": round(avg_loss, 5),
                                "grad_norm": round(grad_norm, 4),
                                "lr": cur_lr,
                                "sec_per_opt": round(dt, 2),
                                "peak_gb": round(peak_gb, 2),
                            }
                        )
                        + "\n"
                    )

                accum_grads = None
                accum_loss = 0.0
                accum_count = 0
                mx.clear_cache()
                if opt_step % 10 == 0:
                    gc.collect()
                t_opt_start = time.perf_counter()

                if stop_requested["flag"]:
                    save_checkpoint(
                        args.out_dir / "latest",
                        projector,
                        optimizer,
                        {**meta_base, "opt_step": opt_step, "best_eval": round(best_eval, 5)},
                        _make_state(epoch, next_b_pos),
                    )
                    print(
                        f"[SAVED] Clean interrupt checkpoint saved at step {opt_step} "
                        f"(ep {epoch}, batch {next_b_pos}/{len(batches)}) -> {args.out_dir / 'latest'}"
                    )
                    return

                if opt_step % args.save_latest_every == 0:
                    save_checkpoint(
                        args.out_dir / "latest",
                        projector,
                        optimizer,
                        {**meta_base, "opt_step": opt_step, "best_eval": round(best_eval, 5)},
                        _make_state(epoch, next_b_pos),
                    )

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    ev = run_eval(opt_step)
                    if math.isfinite(ev) and ev < best_eval:
                        best_eval = ev
                        save_checkpoint(
                            args.out_dir / "best",
                            projector,
                            optimizer,
                            {**meta_base, "opt_step": opt_step, "eval_loss": round(ev, 5)},
                            _make_state(epoch, next_b_pos),
                        )
                        print(f"  [BEST] Saved best projector (eval_loss={ev:.4f}) -> {args.out_dir / 'best'}")

                if opt_step % args.save_every == 0:
                    save_checkpoint(
                        args.out_dir / f"step_{opt_step:05d}",
                        projector,
                        optimizer,
                        {**meta_base, "opt_step": opt_step},
                        _make_state(epoch, next_b_pos),
                    )

        start_batch_idx = 0

    save_checkpoint(
        args.out_dir / "final",
        projector,
        optimizer,
        {**meta_base, "opt_step": opt_step, "best_eval_loss": round(best_eval, 5)},
        _make_state(args.epochs + 1, 0),
    )
    save_checkpoint(
        args.out_dir / "latest",
        projector,
        optimizer,
        {**meta_base, "opt_step": opt_step, "best_eval_loss": round(best_eval, 5)},
        _make_state(args.epochs + 1, 0),
    )
    print(f"\nTraining complete in {(time.perf_counter() - t_run_start) / 60.0:.1f} min! Best eval_loss={best_eval:.4f}")


if __name__ == "__main__":
    main()
