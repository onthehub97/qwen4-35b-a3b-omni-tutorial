"""
Native MLX wrapper for the extracted Qwen3-Omni AuT audio encoder.

Loads all 525 tensors from `checkpoints/aut_encoder/aut_encoder.safetensors`
into `mlx_audio`'s `AudioEncoder` (transposing Conv2D weights from PyTorch
OIHW to MLX OHWI layout) and provides a 16 kHz 128-bin Whisper log-mel
feature extractor.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import AudioEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUT_DIR = REPO_ROOT / "checkpoints" / "aut_encoder"


def load_aut_encoder_mlx(
    aut_dir: str | Path = DEFAULT_AUT_DIR,
    dtype: mx.Dtype = mx.bfloat16,
    freeze: bool = True,
) -> AudioEncoder:
    """Load standalone Qwen3-Omni AuT weights strictly into MLX AudioEncoder."""
    aut_path = Path(aut_dir)
    raw_cfg = json.loads((aut_path / "audio_config.json").read_text())

    # Map audio_config.json fields cleanly to AudioEncoderConfig
    cfg = AudioEncoderConfig(
        num_mel_bins=int(raw_cfg.get("num_mel_bins", 128)),
        encoder_layers=int(raw_cfg.get("encoder_layers", 32)),
        encoder_attention_heads=int(raw_cfg.get("encoder_attention_heads", 20)),
        encoder_ffn_dim=int(raw_cfg.get("encoder_ffn_dim", 5120)),
        d_model=int(raw_cfg.get("d_model", 1280)),
        scale_embedding=bool(raw_cfg.get("scale_embedding", False)),
        max_source_positions=int(raw_cfg.get("max_source_positions", 1500)),
        n_window=int(raw_cfg.get("n_window", 50)),
        output_dim=int(raw_cfg.get("output_dim", 2048)),
        n_window_infer=int(raw_cfg.get("n_window_infer", 800)),
        conv_chunksize=int(raw_cfg.get("conv_chunksize", 500)),
        downsample_hidden_size=int(raw_cfg.get("downsample_hidden_size", 480)),
    )
    encoder = AudioEncoder(cfg)

    weights = mx.load(str(aut_path / "aut_encoder.safetensors"))
    converted = []
    for key, arr in weights.items():
        # PyTorch Conv2d is (out_c, in_c, kH, kW) -> MLX Conv2d is (out_c, kH, kW, in_c)
        if key in ("conv2d1.weight", "conv2d2.weight", "conv2d3.weight") and arr.ndim == 4:
            if arr.shape[2] == 3 and arr.shape[3] == 3 and arr.shape[1] != 3:
                arr = arr.transpose(0, 2, 3, 1)
        if mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(dtype)
        converted.append((key, arr))

    encoder.load_weights(converted, strict=True)
    if freeze:
        encoder.freeze()
    mx.eval(encoder.parameters())
    return encoder


class AuTMelExtractor:
    """16 kHz, 128-bin Whisper-compatible log-mel spectrogram extractor."""

    def __init__(
        self,
        aut_dir: str | Path = DEFAULT_AUT_DIR,
    ) -> None:
        from transformers import WhisperFeatureExtractor

        preproc_path = Path(aut_dir) / "preprocessor_config.json"
        if preproc_path.exists():
            cfg = json.loads(preproc_path.read_text())
            self.sr = int(cfg.get("sampling_rate", 16000))
            self.extractor = WhisperFeatureExtractor(
                feature_size=int(cfg.get("feature_size", 128)),
                sampling_rate=self.sr,
                hop_length=int(cfg.get("hop_length", 160)),
                n_fft=int(cfg.get("n_fft", 400)),
                padding_value=float(cfg.get("padding_value", 0.0)),
            )
        else:
            self.sr = 16000
            self.extractor = WhisperFeatureExtractor(
                feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400
            )

    def extract(
        self,
        waveform: np.ndarray,
        max_seconds: float = 20.0,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> Tuple[mx.array, mx.array]:
        """Convert 1D float32 16 kHz waveform -> (input_features [1, 128, T], attention_mask [1, T])."""
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1) if wav.shape[-1] <= 2 else wav.mean(axis=0)
        max_samples = int(max_seconds * self.sr)
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        if len(wav) < int(0.4 * self.sr):
            wav = np.pad(wav, (0, int(0.4 * self.sr) - len(wav)))

        # Dynamic chunk_length avoids padding a 3s clip out to 30s
        chunk_secs = max(1, int(np.ceil(len(wav) / self.sr)))
        feats = self.extractor(
            wav,
            sampling_rate=self.sr,
            return_attention_mask=True,
            truncation=False,
            padding="longest",
            chunk_length=chunk_secs,
            return_tensors="np",
        )
        # Slice to exact valid mel frames (floor(len(wav) / hop_length))
        valid_frames = max(1, int(len(wav) // 160))
        mel = feats["input_features"][:, :, :valid_frames]
        mask = np.ones((1, mel.shape[-1]), dtype=np.int32)
        return mx.array(mel).astype(dtype), mx.array(mask)


def load_wav_16k(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file (wav/flac/ogg/mp3) as mono float32 at 16 kHz."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target_sr:
        try:
            from scipy.signal import resample_poly
            import math

            g = math.gcd(sr, target_sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        except ImportError:
            n_out = int(round(len(wav) * target_sr / sr))
            wav = np.interp(
                np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav
            ).astype(np.float32)
    return wav


if __name__ == "__main__":
    print("=== MLX AuT Audio Encoder Self-Test ===")
    t0 = time.perf_counter()
    enc = load_aut_encoder_mlx()
    print(f"Loaded strictly (525 tensors) in {time.perf_counter() - t0:.2f}s | active_mem={mx.get_active_memory() / 1024**3:.2f} GiB")

    mel_ext = AuTMelExtractor()
    t = np.linspace(0, 5.0, 5 * 16000, dtype=np.float32)
    wav = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    mel, mask = mel_ext.extract(wav)
    print(f"Mel shape: {mel.shape}, mask shape: {mask.shape}")

    t1 = time.perf_counter()
    out = enc(mel, mask)
    mx.eval(out)
    dt = time.perf_counter() - t1
    has_nan = bool(mx.any(mx.isnan(out)).item())
    print(
        f"AuT output shape: {out.shape} ({out.dtype}) | time={dt * 1000:.1f} ms | "
        f"min={float(out.min().item()):.3f} max={float(out.max().item()):.3f} std={float(out.std().item()):.3f} | nan={has_nan}"
    )
    assert out.ndim == 2 and out.shape[-1] == 2048 and not has_nan
    print("VERDICT: PASS — Native MLX Qwen3-Omni AuT encoder works cleanly!")
