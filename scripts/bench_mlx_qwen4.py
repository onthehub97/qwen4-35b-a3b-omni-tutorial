#!/usr/bin/env python3
"""
MLX Backward-Pass & Memory Benchmark for Qwen4-35B-A3B on Apple Silicon.

Tests:
  1. --tiny-test (5 seconds, <1 GB RAM):
     Instantiates a 4-layer miniature Qwen4ExpModel with the exact hybrid
     architecture (3x GatedDeltaNet + 1x QSA attention + PLE n-gram +
     SparseMoE + HyperConnections), quantizes it with `nn.quantize`, freezes
     the backbone, attaches a trainable SwiGLU audio projector, and runs
     `nn.value_and_grad` to verify gradients flow cleanly through every op.

  2. --model-path /path/to/Qwen4-35B-A3B-MLX:
     Loads the full quantized checkpoint, freezes it, attaches the SwiGLU projector,
     and benchmarks peak unified memory + step latency.

Usage:
    "${MLX_PYTHON:-omlx-cluster-python}" scripts/bench_mlx_qwen4.py --tiny-test --bits 4
    "${MLX_PYTHON:-omlx-cluster-python}" scripts/bench_mlx_qwen4.py --model-path "$QWEN4_BACKBONE_PATH" --grad-checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


class SwiGLUAudioProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify MLX backpropagation through quantized Qwen4-35B-A3B.")
    parser.add_argument("--tiny-test", action="store_true", help="Run fast 4-layer exact-architecture test.")
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN4_BACKBONE_PATH", "mlx-community/Qwen4-35B-A3B-oQ8e-mtp"),
        help="Path to local Qwen4 MLX snapshot or HF repo ID.",
    )
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8], help="Quant bits for --tiny-test.")
    parser.add_argument("--seq-len", type=int, default=512, help="Total sequence length (audio + text).")
    parser.add_argument("--audio-tokens", type=int, default=125, help="Simulated audio token count (~10s @ 12.5Hz).")
    parser.add_argument("--audio-dim", type=int, default=2048, help="AuT output_dim (2048 for Qwen3-Omni).")
    parser.add_argument("--steps", type=int, default=3, help="Number of forward+backward steps.")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable layer-level mx.checkpoint.")
    return parser.parse_args()


def build_tiny_qwen4(ref_config_path: Path, bits: int):
    from mlx_vlm.models.qwen4_exp.config import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    raw = json.loads(ref_config_path.read_text())
    tc_dict = dict(raw["text_config"])
    tc_dict["num_hidden_layers"] = 4
    tc_dict["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    tc_dict["ple_layer_ids"] = [2]
    tc_dict["vocab_size"] = 8192
    tc_dict["ngram_vocab_size_base"] = 4096
    tc_dict["num_experts"] = 16
    tc_dict["num_experts_per_tok"] = 4
    tc_dict["hidden_size"] = 512
    tc_dict["moe_intermediate_size"] = 256
    tc_dict["shared_expert_intermediate_size"] = 256
    tc_dict["ple_embed_dim"] = 512
    tc_dict["num_attention_heads"] = 8
    tc_dict["num_key_value_heads"] = 2
    tc_dict["head_dim"] = 64
    tc_dict["linear_num_key_heads"] = 4
    tc_dict["linear_num_value_heads"] = 8
    tc_dict["linear_key_head_dim"] = 64
    tc_dict["linear_value_head_dim"] = 64
    tc_dict["indexer_n_heads"] = 4
    tc_dict["indexer_head_dim"] = 32
    tc_dict["indexer_budget"] = 128

    mc = ModelConfig.from_dict({**raw, "text_config": tc_dict})
    tc = mc.text_config
    lm = LanguageModel(tc, mc)
    lm.eval()
    mx.eval(lm.parameters())

    nn.quantize(
        lm,
        group_size=64,
        bits=bits,
        class_predicate=lambda path, m: (
            hasattr(m, "to_quantized")
            and hasattr(m, "weight")
            and m.weight.shape[-1] % 64 == 0
            and "gate" not in path.split(".")[-1]
        ),
    )
    lm.freeze()
    lm.train()
    mx.eval(lm.parameters())
    eos_id = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else int(tc.eos_token_id or 0)
    return lm, tc.hidden_size, eos_id % tc.vocab_size, tc.vocab_size


def disable_vendor_fused_inference_kernels() -> None:
    """Disable oMLX custom Metal inference-only fused kernels so MLX autograd runs cleanly."""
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
    print("Disabled inference-only Metal kernels (mrope, hc_fused, attn_fused, depthwise_conv1d, hc_projection) for autograd.")


def load_full_qwen4(model_path: str | Path):
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    disable_vendor_fused_inference_kernels()
    from mlx_vlm import load

    print(f"Loading full MLX model from {model_path}...")
    t0 = time.perf_counter()
    model, _processor = load(str(model_path))
    lm = model.language_model
    if hasattr(model, "vision_tower"):
        del model.vision_tower
    del model
    mx.clear_cache()
    lm.freeze()
    lm.train()
    mx.eval(lm.parameters())
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={mx.get_active_memory() / 1024**3:.2f} GiB")
    tc = lm.args
    eos_id = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else int(tc.eos_token_id)
    return lm, int(tc.hidden_size), eos_id, int(tc.vocab_size)


class StopGradIndexer(nn.Module):
    """Wraps QSA discrete block indexer so autograd never differentiates into put_along_axis."""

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
    """Wraps a Qwen4ExpDecoderLayer with mx.checkpoint for low activation memory."""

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


def patch_qsa_indexers_for_grad(lm) -> int:
    patched = 0
    for layer in lm.model.layers:
        attn = getattr(layer, "self_attn", None)
        indexer = getattr(attn, "indexer", None)
        if indexer is not None and not isinstance(indexer, StopGradIndexer):
            attn.indexer = StopGradIndexer(indexer)
            patched += 1
        ple = layer["ple"] if "ple" in layer else None
        if ple is not None and "ple_embedding" in ple and not isinstance(ple["ple_embedding"], StopGradIndexer):
            ple.ple_embedding = StopGradIndexer(ple["ple_embedding"])
    return patched


def wrap_layers_with_checkpoint(lm) -> None:
    lm.model.layers = [CheckpointedDecoderLayer(layer) for layer in lm.model.layers]


def main() -> None:
    args = parse_args()

    print(f"=== MLX Qwen4 Backward-Pass Benchmark (mlx {mx.__version__}) ===")
    if args.tiny_test:
        print(f"Mode: TINY 4-layer exact-architecture test ({args.bits}-bit quantized)")
        cfg_path = Path(args.model_path) / "config.json"
        if not cfg_path.exists():
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(args.model_path, "config.json"))
        lm, hidden_size, eos_id, vocab_size = build_tiny_qwen4(cfg_path, args.bits)
        audio_dim = hidden_size
        proj_hidden = hidden_size * 2
    else:
        print("Mode: FULL Qwen4-35B-A3B checkpoint")
        lm, hidden_size, eos_id, vocab_size = load_full_qwen4(args.model_path)
        audio_dim = args.audio_dim
        proj_hidden = 3072

    n_patched = patch_qsa_indexers_for_grad(lm)
    print(f"Patched {n_patched} QSA discrete indexer(s) with mx.stop_gradient.")

    if args.grad_checkpoint:
        wrap_layers_with_checkpoint(lm)
        print("Enabled mx.checkpoint on all decoder layers.")

    projector = SwiGLUAudioProjector(audio_dim, proj_hidden, hidden_size)
    mx.eval(projector.parameters())
    optimizer = optim.AdamW(learning_rate=1e-3)

    text_len = max(16, args.seq_len - args.audio_tokens)
    print(f"hidden_size={hidden_size} | eos_id={eos_id} | audio_tokens={args.audio_tokens} | text_tokens={text_len}")

    def loss_fn(proj: SwiGLUAudioProjector, dummy_audio: mx.array, text_ids: mx.array) -> mx.array:
        audio_embeds = proj(dummy_audio).astype(mx.bfloat16)
        text_embeds = mx.stop_gradient(lm.model.embed_tokens(text_ids).astype(mx.bfloat16))
        inputs_embeds = mx.concatenate([audio_embeds, text_embeds], axis=1)

        ple_ids = mx.concatenate(
            [mx.full((1, args.audio_tokens), eos_id, dtype=mx.int32), text_ids.astype(mx.int32)],
            axis=1,
        )

        pos_1d = mx.arange(inputs_embeds.shape[1], dtype=mx.int32)[None, None, :]
        position_ids = mx.tile(pos_1d, (3, 1, 1))

        hidden = lm.model(ple_ids, inputs_embeds=inputs_embeds, position_ids=position_ids)
        shift_hidden = hidden[:, args.audio_tokens - 1 : -1, :]
        logits = lm.lm_head(shift_hidden).astype(mx.float32)
        return nn.losses.cross_entropy(logits, text_ids, reduction="mean")

    loss_and_grad = nn.value_and_grad(projector, loss_fn)
    mx.reset_peak_memory()

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        dummy_audio = mx.random.normal((1, args.audio_tokens, audio_dim)).astype(mx.bfloat16)
        dummy_text_ids = mx.random.randint(10, min(vocab_size - 1, 4000), (1, text_len))

        loss, grads = loss_and_grad(projector, dummy_audio, dummy_text_ids)
        optimizer.update(projector, grads)
        mx.eval(loss, projector.parameters(), optimizer.state)

        flat_grads = [g for _, g in tree_flatten(grads)]
        grad_norm = float(mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat_grads)).item())
        loss_val = float(loss.item())
        dt = time.perf_counter() - t0
        peak_gb = mx.get_peak_memory() / 1024**3
        active_gb = mx.get_active_memory() / 1024**3

        print(
            f"  Step {step}/{args.steps} | loss={loss_val:.4f} | grad_norm={grad_norm:.4f} | "
            f"active={active_gb:.2f} GiB | peak={peak_gb:.2f} GiB | time={dt:.2f}s"
        )
        if not (loss_val == loss_val) or grad_norm == 0.0 or not (grad_norm == grad_norm):
            raise RuntimeError(f"Bad loss ({loss_val}) or grad_norm ({grad_norm})!")

    print("\nVERDICT: PASS — MLX backward pass through quantized Qwen4 (GatedDeltaNet + QSA + PLE + 3D MoE) succeeded!")


if __name__ == "__main__":
    main()
