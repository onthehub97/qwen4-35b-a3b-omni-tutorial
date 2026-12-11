#!/usr/bin/env python3
"""
Package Qwen4-35b-a3b-omni as a self-contained oMLX + MLX-VLM multimodal model.

Produces:
  1. Full self-contained oMLX model directory (`$OMLX_MODELS_DIR/Qwen4-35b-a3b-omni`
     or `~/.omlx/models/Qwen4-35b-a3b-omni`):
       - model-00001..00013-of-00014.safetensors (base Qwen4-35B-A3B-oQ8e-mtp)
       - model-00014-of-00014.safetensors       (Qwen3-Omni AuT 648M BF16 + Stage 1B SwiGLU projector 18.88M BF16)
       - model.safetensors.index.json            (unified 14-shard weight map)
       - modeling_qwen4_omni.py                  (self-contained MLX-VLM model_file: text + vision + video + audio)
       - processing_qwen4.py / encoding_qwen4.py (Qwen4OmniProcessor with native 128-mel AuT audio + vision + video)
       - config.json / capabilities.json         (full oMLX & HF capabilities metadata)
       - generation_config.json                  (recommended voice-agent sampling incl. repetition_penalty=1.08)
       - audio_preprocessor_config.json          (16 kHz 128-mel AuT frontend config)
       - README.md                               (full model card + tag reference + Stage 1B benchmarks)
  2. Low-bandwidth BF16 projector export (~36 MB):
       exports/Qwen4-35b-a3b-omni-projector-bf16/
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BASE_MODEL = os.environ.get(
    "QWEN4_BACKBONE_PATH", "mlx-community/Qwen4-35B-A3B-oQ8e-mtp"
)
DEFAULT_AUT_DIR = REPO_ROOT / "checkpoints" / "aut_encoder"
DEFAULT_PROJECTOR_DIR = REPO_ROOT / "checkpoints" / "stage1b_omni" / "best"
DEFAULT_OUT_DIR = (
    Path(os.environ.get("OMLX_MODELS_DIR", str(Path.home() / ".omlx" / "models")))
    / "Qwen4-35b-a3b-omni"
)
DEFAULT_EXPORT_DIR = REPO_ROOT / "exports" / "Qwen4-35b-a3b-omni-projector-bf16"
OMLX_MODEL_SETTINGS = Path.home() / ".omlx" / "model_settings.json"


MODELING_QWEN4_OMNI_PY = '''"""modeling_qwen4_omni.py -- Self-contained MLX-VLM / oMLX architecture for Qwen4-35b-a3b-omni.

Combines:
  - Qwen4-35B-A3B-oQ8e-mtp backbone (40-layer GatedDeltaNet + QSA + 20.5B PLE + 27-layer ViT + MTP)
  - Standalone Qwen3-Omni AuT audio encoder (32 layers, 647.93M BF16, 128-mel @ 12.5 Hz)
  - Stage 1B trained SwiGLU audio projector (2048 -> 3072 -> 2048, 18.88M BF16)

Loaded automatically by mlx-vlm >= 0.7.1 / oMLX via `config.json["model_file"]`.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)


def _ensure_qwen4_exp_registered() -> None:
    """Expose oMLX's vendored mlx_vlm.models.qwen4_exp and register qwen4_omni prompt format."""
    try:
        from omlx.patches.mlx_vlm_qwen4_exp_compat import (
            apply_mlx_vlm_qwen4_exp_compat_patch,
        )

        apply_mlx_vlm_qwen4_exp_compat_patch()
    except Exception as exc:  # noqa: BLE001
        logger.debug("oMLX qwen4_exp compat patch unavailable (%s); trying direct import", exc)

    try:
        import mlx_vlm.prompt_utils as prompt_utils
        import mlx_vlm.utils as mlx_vlm_utils

        prompt_utils.MODEL_CONFIG.setdefault(
            "qwen4_omni", prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
        )
        mlx_vlm_utils.MODEL_REMAPPING.setdefault("qwen4_omni", "qwen4_exp")
    except Exception:  # noqa: BLE001
        pass


_ensure_qwen4_exp_registered()

from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig  # noqa: E402
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import AudioEncoder as AuTEncoder  # noqa: E402
from mlx_vlm.models.base import BaseModelConfig, InputEmbeddingsFeatures  # noqa: E402
from mlx_vlm.models.qwen3_vl.config import _config_kwargs, _maybe_deserialize_config  # noqa: E402
from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import (  # noqa: E402
    ModelConfig as Qwen4ExpModelConfig,
    TextConfig,
    VisionConfig,
)
from mlx_vlm.models.qwen4_exp.language import (  # noqa: E402
    LanguageModel as Qwen4ExpLanguageModel,
    Qwen4ExpMTPModule,
    configure_mtp_runtime,
    configure_ple_runtime,
    get_mtp_runtime,
)
from mlx_vlm.models.qwen4_exp.qwen4_exp import Model as Qwen4ExpModel  # noqa: E402
from mlx_vlm.models.qwen4_exp.vision import VisionModel  # noqa: E402


@dataclass
class AudioConfig(BaseModelConfig):
    model_type: str = "qwen3_omni_moe_audio_encoder"
    num_mel_bins: int = 128
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    d_model: int = 1280
    scale_embedding: bool = False
    max_source_positions: int = 1500
    n_window: int = 50
    output_dim: int = 2048
    n_window_infer: int = 800
    conv_chunksize: int = 500
    downsample_hidden_size: int = 480


@dataclass
class AudioProjectorConfig(BaseModelConfig):
    in_dim: int = 2048
    hidden_dim: int = 3072
    out_dim: int = 2048
    activation: str = "swiglu"


@dataclass
class ModelConfig(Qwen4ExpModelConfig):
    audio_config: Optional[AudioConfig] = None
    audio_projector_config: Optional[AudioProjectorConfig] = None
    audio_token_id: int = 248076
    audio_token_index: Optional[int] = None
    audio_start_token_id: int = 248070
    audio_end_token_id: int = 248071
    boa_token_id: int = 248070
    eoa_token_id: int = 248071
    capabilities: Optional[Dict[str, Any]] = None
    model_path: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        if self.audio_token_index is None:
            self.audio_token_index = self.audio_token_id
        if self.audio_config is None:
            self.audio_config = AudioConfig()
        elif isinstance(self.audio_config, dict):
            self.audio_config = AudioConfig.from_dict(self.audio_config)
        if self.audio_projector_config is None:
            self.audio_projector_config = AudioProjectorConfig(
                in_dim=self.audio_config.output_dim,
                hidden_dim=3072,
                out_dim=self.text_config.hidden_size,
            )
        elif isinstance(self.audio_projector_config, dict):
            self.audio_projector_config = AudioProjectorConfig.from_dict(
                self.audio_projector_config
            )

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        params["vision_config"] = _maybe_deserialize_config(
            VisionConfig, params.get("vision_config")
        )
        params["text_config"] = _maybe_deserialize_config(
            TextConfig, params.get("text_config"), require_all_fields=True
        )
        if isinstance(params.get("audio_config"), dict):
            params["audio_config"] = AudioConfig.from_dict(params["audio_config"])
        if isinstance(params.get("audio_projector_config"), dict):
            params["audio_projector_config"] = AudioProjectorConfig.from_dict(
                params["audio_projector_config"]
            )
        return cls(**_config_kwargs(cls, params))


class SwiGLUAudioProjector(nn.Module):
    """Trained Stage 1A + Stage 1B SwiGLU bridge: AuT (2048) -> Qwen4 (2048)."""

    def __init__(self, in_dim: int = 2048, hidden_dim: int = 3072, out_dim: int = 2048) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _build_aut_encoder(audio_cfg: AudioConfig) -> AuTEncoder:
    enc_cfg = AudioEncoderConfig(
        num_mel_bins=int(audio_cfg.num_mel_bins),
        encoder_layers=int(audio_cfg.encoder_layers),
        encoder_attention_heads=int(audio_cfg.encoder_attention_heads),
        encoder_ffn_dim=int(audio_cfg.encoder_ffn_dim),
        d_model=int(audio_cfg.d_model),
        scale_embedding=bool(audio_cfg.scale_embedding),
        max_source_positions=int(audio_cfg.max_source_positions),
        n_window=int(audio_cfg.n_window),
        output_dim=int(audio_cfg.output_dim),
        n_window_infer=int(audio_cfg.n_window_infer),
        conv_chunksize=int(audio_cfg.conv_chunksize),
        downsample_hidden_size=int(audio_cfg.downsample_hidden_size),
    )
    return AuTEncoder(enc_cfg)


class Qwen4OmniLanguageModel(Qwen4ExpLanguageModel):
    """Qwen4ExpLanguageModel that masks `<|audio_pad|>` positions to `eos_ple_id` for PLE lookup.

    Ensures 100% parity with Stage 1A/1B training: PLE n-grams never leak into
    or across continuous audio spans during multimodal prefill.
    """

    def __init__(self, args: TextConfig, config: ModelConfig):
        super().__init__(args, config)
        self._audio_token_id = int(getattr(config, "audio_token_id", 248076))
        eos = args.eos_token_id
        self._eos_ple_id = int(eos[0] if isinstance(eos, list) else (eos or 248044))

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        if inputs is not None and inputs_embeds is not None:
            inputs = mx.where(inputs == self._audio_token_id, self._eos_ple_id, inputs)
        return super().__call__(
            inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
        )


class Model(Qwen4ExpModel):
    """Unified Qwen4-35B-A3B Omni model: text + image + video + audio -> text / tags / tool calls."""

    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config

        # Configure Qwen4 PLE residency (default RAM-resident for peak throughput) & MTP.
        model_path = config.model_path or str(Path(__file__).resolve().parent)
        ple_mode = os.environ.get("QWEN4_OMNI_PLE_MODE", "resident")
        mtp_env = os.environ.get("QWEN4_OMNI_MTP", "1").lower()
        mtp_want = mtp_env not in ("0", "false", "no", "off")
        try:
            configure_ple_runtime(model_path, mode=ple_mode)
            configure_mtp_runtime(model_path, enabled=mtp_want)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qwen4-Omni runtime configuration fallback: %s", exc)

        if config.vision_config is not None:
            self.vision_tower = VisionModel(config.vision_config)
        self.language_model = Qwen4OmniLanguageModel(config.text_config, config)
        if get_mtp_runtime().enabled:
            self.mtp = Qwen4ExpMTPModule(config.text_config)
            self.language_model.bind_mtp_owner(self)

        if config.audio_config is not None:
            self.audio_tower = _build_aut_encoder(config.audio_config)
            proj_cfg = config.audio_projector_config or AudioProjectorConfig(
                in_dim=config.audio_config.output_dim,
                hidden_dim=3072,
                out_dim=config.text_config.hidden_size,
            )
            self.audio_projector = SwiGLUAudioProjector(
                in_dim=int(proj_cfg.in_dim),
                hidden_dim=int(proj_cfg.hidden_dim),
                out_dim=int(proj_cfg.out_dim),
            )

    def _encode_audio(
        self,
        input_features: mx.array,
        input_features_mask: Optional[mx.array] = None,
    ) -> mx.array:
        """Encode 128-mel spectrogram batch into concatenated projected audio tokens (N_tot, hidden)."""
        feats = input_features
        if feats.ndim == 2:
            feats = feats[None, :, :]
        target_dtype = self.audio_projector.norm.weight.dtype
        feats = feats.astype(target_dtype)

        if input_features_mask is None:
            mask = mx.ones((feats.shape[0], feats.shape[-1]), dtype=mx.int32)
        else:
            mask = input_features_mask
            if mask.ndim == 1:
                mask = mask[None, :]

        # Encode each audio clip at its exact unpadded length so Conv2d windowing matches training.
        clip_embs: List[mx.array] = []
        n_clips = int(feats.shape[0])
        for i in range(n_clips):
            valid_len = int(mx.sum(mask[i] > 0).item())
            valid_len = max(1, min(valid_len, int(feats.shape[-1])))
            mel_i = feats[i : i + 1, :, :valid_len]
            mask_i = mx.ones((1, valid_len), dtype=mx.int32)
            aut_out = self.audio_tower(mel_i, mask_i)
            proj_out = self.audio_projector(aut_out.astype(target_dtype))
            clip_embs.append(proj_out)

        return clip_embs[0] if len(clip_embs) == 1 else mx.concatenate(clip_embs, axis=0)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        input_features = kwargs.pop("input_features", None)
        input_features_mask = kwargs.pop("input_features_mask", None)
        if input_features_mask is None:
            input_features_mask = kwargs.pop("feature_attention_mask", None)

        embed_features = super().get_input_embeddings(
            input_ids=input_ids, pixel_values=pixel_values, **kwargs
        )

        if input_features is not None and hasattr(self, "audio_tower"):
            inputs_embeds = embed_features.inputs_embeds
            audio_features = self._encode_audio(input_features, input_features_mask)
            audio_features = audio_features.astype(inputs_embeds.dtype)

            audio_mask = input_ids == self.config.audio_token_id
            n_audio_tokens = int(mx.sum(audio_mask).item())
            n_audio_features = int(audio_features.shape[0])
            if n_audio_tokens != n_audio_features:
                raise ValueError(
                    f"Audio features and <|audio_pad|> tokens do not match: "
                    f"tokens={n_audio_tokens}, features={n_audio_features}"
                )

            mask_3d = mx.broadcast_to(audio_mask[..., None], inputs_embeds.shape)
            inputs_embeds = masked_scatter(inputs_embeds, mask_3d, audio_features)
            return InputEmbeddingsFeatures(
                inputs_embeds=inputs_embeds,
                position_ids=embed_features.position_ids,
                rope_deltas=embed_features.rope_deltas,
            )

        return embed_features

    def sanitize(self, weights):
        audio_weights = {}
        backbone_weights = {}
        for k, v in weights.items():
            if k.startswith("audio_tower.") or k.startswith("audio_projector."):
                if (
                    k in ("audio_tower.conv2d1.weight", "audio_tower.conv2d2.weight", "audio_tower.conv2d3.weight")
                    and v.ndim == 4
                    and v.shape[2] == 3
                    and v.shape[3] == 3
                    and v.shape[1] != 3
                ):
                    v = v.transpose(0, 2, 3, 1)
                audio_weights[k] = v
            else:
                backbone_weights[k] = v

        sanitized = super().sanitize(backbone_weights)
        sanitized.update(audio_weights)
        return sanitized


__all__ = [
    "AudioConfig",
    "AudioProjectorConfig",
    "Model",
    "ModelConfig",
    "Qwen4OmniLanguageModel",
    "SwiGLUAudioProjector",
    "TextConfig",
    "VisionConfig",
]
'''


CAPABILITIES_METADATA = {
    "name": "Qwen4-35b-a3b-omni",
    "architecture": "Qwen4OmniForConditionalGeneration",
    "base_backbone": "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
    "audio_encoder": "Qwen/Qwen3-Omni-30B-A3B-Instruct (AuT 647.93M BF16, 32L, 12.5 Hz)",
    "audio_projector": "SwiGLU (2048 -> 3072 -> 2048, 18.88M BF16, Stage 1A + Stage 1B)",
    "input_modalities": ["text", "image", "video", "audio"],
    "output_modalities": ["text", "structured_tags", "tool_calls"],
    "context_length": 1048576,
    "quantization": {
        "backbone": "oQ8e (8-bit affine + 20.5B PLE + Lightning MTP)",
        "audio_tower": "bfloat16",
        "audio_projector": "bfloat16",
    },
    "features": {
        "vision": True,
        "video": True,
        "audio_understanding": True,
        "audio_output_tts": False,
        "tool_calling": True,
        "thinking_reasoning": True,
        "reasoning_efforts": ["off", "low", "high", "xhigh"],
        "mtp_speculative_decoding": True,
        "prefix_kv_caching": True,
    },
    "audio_capabilities": {
        "sampling_rate_hz": 16000,
        "mel_bins": 128,
        "frame_rate_hz": 12.5,
        "max_recommended_clip_seconds": 30.0,
        "tasks": [
            "asr_clean_and_noisy",
            "telephony_narrowband_asr",
            "conversational_disfluency_asr",
            "speech_emotion_recognition",
            "speaking_pace_estimation",
            "emotion_aware_voice_agent",
            "call_center_turn_taking",
            "answering_machine_detection",
            "telephony_progress_tones",
            "dtmf_tone_detection",
            "broken_line_unintelligible_recovery",
            "nonverbal_vocalization_detection",
            "general_audio_captioning",
            "music_understanding",
            "audio_question_answering",
        ],
        "supported_emotions": [
            "neutral",
            "happy",
            "sad",
            "angry",
            "fearful",
            "disgust",
            "surprised",
            "calm",
            "confused",
        ],
        "supported_delivery_styles": [
            "default",
            "normal",
            "strong",
            "laughing",
            "whisper",
            "enunciated",
            "happy",
            "sad",
            "confused",
        ],
        "supported_nonverbals": [
            "laughter",
            "sigh",
            "cough",
            "throat clearing",
            "sneeze",
            "sniff",
        ],
        "supported_structured_tags": {
            "user_state": '<user_state emotion="..." tone="..." pace="slow|normal|fast" urgency="low|medium|high" lang="en" />',
            "turn_taking": '<turn_status status="complete|incomplete" /> / <wait />',
            "amd": '<call_endpoint type="human|voicemail|ivr|answering_machine" />',
            "telephony_tone": '<telephony_tone type="dial_tone|ringback|busy_signal|voicemail_beep|dtmf" region="US|UK|EU" /> / <hangup reason="busy" />',
            "audio_quality": '<audio_quality status="unintelligible" reason="packet_drop_static" />',
            "audio_event": '<audio_event type="cough|sigh|laughter|sneeze|sniff|throat clearing" />',
        },
        "dtmf_note": "Detects DTMF presence at 100% accuracy; for exact multi-digit keypad strings, pair with SIP RFC 2833/4733 or a Goertzel DSP filter.",
    },
    "recommended_sampling": {
        "temperature": 0.4,
        "top_p": 0.9,
        "repetition_penalty": 1.08,
        "voice_agent_reasoning_effort": "off",
    },
    "stage1b_benchmarks": {
        "smart_turn_acc": 0.950,
        "telephony_tone_type_acc": 1.000,
        "broken_line_recovery_acc": 1.000,
        "telephony_amd_4class_acc": 0.850,
        "vocalsound_nonverbal_acc": 0.850,
        "voice_agent_emotion_acc": 0.850,
        "expresso_emotion_acc": 0.950,
        "ravdess_unseen_8class_acc": 0.700,
        "crema_d_unseen_6class_acc": 0.650,
        "vystadial_telephony_wer": 0.0571,
        "disfluency_speech_wer": 0.1489,
        "librispeech_other_wer": 0.1103,
        "librispeech_clean_wer": 0.1175,
        "clotho_aqa_f1": 0.850,
    },
}


README_MD = """---
license: apache-2.0
pipeline_tag: any-to-any
library_name: mlx-vlm
tags:
  - qwen4
  - qwen4-omni
  - omni
  - audio
  - speech
  - vision
  - video
  - voice-agent
  - call-center
  - emotion-recognition
  - mlx
  - omlx
base_model:
  - mlx-community/Qwen4-35B-A3B-oQ8e-mtp
  - Qwen/Qwen3-Omni-30B-A3B-Instruct
language:
  - en
---

# Qwen4-35b-a3b-omni (oMLX / MLX-VLM)

An English-first, emotion-aware, call-center-capable **Qwen4-35B-A3B Omni** model packaged ready for **oMLX** and **MLX-VLM**.
It fuses the frozen **Qwen4-35B-A3B-oQ8e-mtp** backbone (preserving 100% of its native text, reasoning, tool calling, vision, and video capabilities) with the standalone **Qwen3-Omni AuT audio encoder** (647.93M BF16, 12.5 Hz) via a **Stage 1A + Stage 1B trained 18.88M SwiGLU audio projector**.

> Speech output is designed to be handled downstream by a streaming TTS engine, keeping KV-cache growth minimal and latency low.

## Capabilities

- **Modalities:** Text + Image + Video + Audio (16 kHz mono, 128-bin Whisper mel @ 12.5 Hz) → Text / Structured Call-Center XML Tags / Tool Calls
- **Context Window:** 1,048,576 tokens (1M)
- **Reasoning Efforts:** `off` (recommended for real-time voice agent), `low`, `high`, `xhigh`
- **Supported Emotions (9):** `neutral`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`, `calm`, `confused`
- **Supported Non-Verbals (6):** `laughter`, `sigh`, `cough`, `throat clearing`, `sneeze`, `sniff`
- **Structured Call-Center Tags:**
  - `<user_state emotion="..." tone="..." pace="slow|normal|fast" urgency="low|medium|high" lang="en" />`
  - `<turn_status status="complete|incomplete" />` + `<wait />`
  - `<call_endpoint type="human|voicemail|ivr|answering_machine" />`
  - `<telephony_tone type="dial_tone|ringback|busy_signal|voicemail_beep|dtmf" region="US|UK|EU" />` + `<hangup reason="busy" />`
  - `<audio_quality status="unintelligible" reason="packet_drop_static" />`
  - `<audio_event type="..." />`

## Stage 1B Held-Out Evaluation (`380` clips, `18` sources)

| Capability | Benchmark | Score |
|---|---|---:|
| Call-Center Turn-Taking | `smart_turn` (natural human) | **95.0%** |
| Telephony Progress & DTMF Tone Class | `telephony_tones` (US/UK/EU) | **100.0%** |
| Broken-Line Recovery | `broken_line` | **100.0%** |
| Answering Machine Detection (AMD) | `telephony_amd` (4-class) | **85.0%** |
| Non-Verbal Vocalizations | `vocalsound` (6-class) | **85.0%** |
| Voice-Agent Emotion Adaptation | `distill_eval` (unseen) | **85.0%** |
| Speech Emotion Recognition | `expresso` / `ravdess` (8-cl) / `crema_d` (6-cl) | **95.0% / 70.0% / 65.0%** |
| Real Telephony ASR | `vystadial_telephony` | **5.71% WER** |
| Conversational Disfluency ASR | `disfluency_speech` | **14.89% WER** |
| Hard / Clean Speech ASR | `librispeech_other` / `librispeech_clean` | **11.03% / 11.75% WER** |
| Audio Question Answering | `clotho_aqa` | **85.0% F1** |

## Recommended Serving Settings (oMLX)

- `trust_remote_code`: `true` (loads `Qwen4OmniProcessor`)
- `qwen4_ple_ssd_offload`: `false` (RAM-resident PLE on 96 GB+ unified memory; set `QWEN4_OMNI_PLE_MODE=mmap` on 64 GB Macs)
- `temperature`: `0.4`, `top_p`: `0.9`, `repetition_penalty`: `1.08`
- `reasoning_effort`: `"off"` for low-latency voice turns
"""


def patch_encoding_qwen4(src_text: str) -> str:
    """Allow OpenAI `input_audio` parts alongside Qwen4's native `audio` / `audio_url`."""
    target = 'elif ptype in ("audio", "audio_url"):'
    replacement = 'elif ptype in ("audio", "audio_url", "input_audio"):'
    if target not in src_text:
        raise RuntimeError("Could not locate audio branch in encoding_qwen4.py")
    return src_text.replace(target, replacement, 1)


def build_processing_qwen4_omni(src_text: str) -> str:
    """Extend Qwen4VLProcessor into Qwen4OmniProcessor with native 128-mel AuT audio support."""
    header_inject = """import json
from pathlib import Path
import numpy as np
from transformers import WhisperFeatureExtractor
"""
    if "from __future__ import annotations\n" not in src_text:
        raise RuntimeError("Unexpected processing_qwen4.py header")
    out = src_text.replace(
        "from __future__ import annotations\n",
        "from __future__ import annotations\n\n" + header_inject,
        1,
    )

    omni_addon = '''

def _aut_output_length(n_frames: int) -> int:
    """Exact Conv2d output token count matching Qwen3-Omni AuT AudioEncoder."""
    leave = n_frames % 100
    feat = (leave - 1) // 2 + 1
    return int((((feat - 1) // 2 + 1) - 1) // 2 + 1 + (n_frames // 100) * 13)


class Qwen4OmniProcessor(Qwen4VLProcessor):
    """Qwen4 Omni multimodal processor: text + image + video + 16 kHz AuT audio."""

    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"
    supports_multiple_audio = True

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        **kwargs,
    ):
        video_processor = kwargs.pop("video_processor", None)
        feature_extractor = kwargs.pop("feature_extractor", None)
        ProcessorMixin.__init__(self, image_processor, tokenizer, chat_template=chat_template)
        self.video_processor = video_processor
        self.image_token = (
            "<|image_pad|>"
            if not hasattr(tokenizer, "image_token")
            else tokenizer.image_token
        )
        self.video_token = (
            "<|video_pad|>"
            if not hasattr(tokenizer, "video_token")
            else tokenizer.video_token
        )
        self.image_token_id = (
            tokenizer.image_token_id
            if getattr(tokenizer, "image_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.image_token)
        )
        self.video_token_id = (
            tokenizer.video_token_id
            if getattr(tokenizer, "video_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.video_token)
        )
        self.vision_start_token = (
            "<|vision_start|>"
            if not hasattr(tokenizer, "vision_start_token")
            else tokenizer.vision_start_token
        )
        self.vision_end_token = (
            "<|vision_end|>"
            if not hasattr(tokenizer, "vision_end_token")
            else tokenizer.vision_end_token
        )
        self.vision_start_token_id = (
            tokenizer.vision_start_token_id
            if getattr(tokenizer, "vision_start_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_start_token)
        )
        self.vision_end_token_id = (
            tokenizer.vision_end_token_id
            if getattr(tokenizer, "vision_end_token_id", None)
            else tokenizer.convert_tokens_to_ids(self.vision_end_token)
        )
        self.audio_token = "<|audio_pad|>"
        self.audio_start_token = "<|audio_start|>"
        self.audio_end_token = "<|audio_end|>"
        self.audio_token_id = int(
            tokenizer.convert_tokens_to_ids(self.audio_token)
            if tokenizer is not None
            else 248076
        )
        self.audio_start_token_id = int(
            tokenizer.convert_tokens_to_ids(self.audio_start_token)
            if tokenizer is not None
            else 248070
        )
        self.audio_end_token_id = int(
            tokenizer.convert_tokens_to_ids(self.audio_end_token)
            if tokenizer is not None
            else 248071
        )
        if feature_extractor is not None:
            self.feature_extractor = feature_extractor
        else:
            self.feature_extractor = self._build_default_feature_extractor()

        # Wire Qwen4 tool-calling metadata for oMLX if available
        if tokenizer is not None:
            try:
                from mlx_vlm.tools.parsers import qwen3_coder

                tokenizer.has_tool_calling = True
                tokenizer.tool_call_start = qwen3_coder.tool_call_start
                tokenizer.tool_call_end = qwen3_coder.tool_call_end
                tokenizer.tool_parser = qwen3_coder.parse_tool_call
            except Exception:
                pass

    @staticmethod
    def _build_default_feature_extractor() -> WhisperFeatureExtractor:
        cfg_path = Path(__file__).resolve().parent / "audio_preprocessor_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            return WhisperFeatureExtractor(
                feature_size=int(cfg.get("feature_size", 128)),
                sampling_rate=int(cfg.get("sampling_rate", 16000)),
                hop_length=int(cfg.get("hop_length", 160)),
                n_fft=int(cfg.get("n_fft", 400)),
                padding_value=float(cfg.get("padding_value", 0.0)),
            )
        return WhisperFeatureExtractor(
            feature_size=128,
            sampling_rate=16000,
            hop_length=160,
            n_fft=400,
            padding_value=0.0,
        )

    @property
    def model_input_names(self):
        return super().model_input_names + ["input_features", "input_features_mask"]

    def _extract_audio_features(
        self, audio_list: list[Any], max_seconds: float = 30.0
    ) -> tuple[dict[str, np.ndarray], list[int]]:
        sr = int(getattr(self.feature_extractor, "sampling_rate", 16000))
        hop = int(getattr(self.feature_extractor, "hop_length", 160))
        max_samples = int(max_seconds * sr)
        min_samples = int(0.4 * sr)

        mels: list[np.ndarray] = []
        lengths: list[int] = []
        token_counts: list[int] = []

        for item in audio_list:
            if isinstance(item, tuple) and len(item) == 2:
                wav, item_sr = item
                wav = np.asarray(wav, dtype=np.float32)
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1) if wav.shape[-1] <= 2 else wav.mean(axis=0)
                if int(item_sr) != sr and len(wav) > 0:
                    n_out = max(1, int(round(len(wav) * sr / float(item_sr))))
                    wav = np.interp(
                        np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav
                    ).astype(np.float32)
            else:
                wav = np.asarray(item, dtype=np.float32)
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1) if wav.shape[-1] <= 2 else wav.mean(axis=0)

            if len(wav) > max_samples:
                wav = wav[:max_samples]
            if len(wav) < min_samples:
                wav = np.pad(wav, (0, min_samples - len(wav)))

            chunk_secs = max(1, int(np.ceil(len(wav) / sr)))
            feats = self.feature_extractor(
                wav,
                sampling_rate=sr,
                return_attention_mask=True,
                truncation=False,
                padding="longest",
                chunk_length=chunk_secs,
                return_tensors="np",
            )
            valid_frames = max(1, int(len(wav) // hop))
            mel = feats["input_features"][0, :, :valid_frames].astype(np.float32)
            mels.append(mel)
            lengths.append(valid_frames)
            token_counts.append(_aut_output_length(valid_frames))

        max_t = max(lengths)
        n_mels = mels[0].shape[0]
        stacked = np.zeros((len(mels), n_mels, max_t), dtype=np.float32)
        mask = np.zeros((len(mels), max_t), dtype=np.int32)
        for i, (mel, ln) in enumerate(zip(mels, lengths)):
            stacked[i, :, :ln] = mel
            mask[i, :ln] = 1

        return {"input_features": stacked, "input_features_mask": mask}, token_counts

    def _expand_audio_pad_ids(
        self, ids: list[int], audio_counts_iter
    ) -> list[int]:
        out: list[int] = []
        for tok in ids:
            t = int(tok)
            if t == self.audio_token_id:
                out.extend([self.audio_token_id] * int(next(audio_counts_iter)))
            else:
                out.append(t)
        return out

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        audio=None,
        input_ids=None,
        **kwargs,
    ) -> BatchFeature:
        if audio is None:
            audio = kwargs.pop("audios", None)
        else:
            kwargs.pop("audios", None)

        has_audio = audio is not None and (
            not isinstance(audio, (list, tuple)) or len(audio) > 0
        )
        if not has_audio:
            return super().__call__(
                images=images, text=text, videos=videos, input_ids=input_ids, **kwargs
            )

        audio_list = list(audio) if isinstance(audio, list) else [audio]
        audio_features, audio_token_counts = self._extract_audio_features(audio_list)

        return_tensors = kwargs.pop("return_tensors", None)
        base_out = super().__call__(
            images=images,
            text=text,
            videos=videos,
            input_ids=input_ids,
            return_tensors=None,
            **kwargs,
        )

        raw_ids = base_out["input_ids"]
        if raw_ids and isinstance(raw_ids[0], int):
            raw_ids = [raw_ids]

        n_audio_pads = sum(
            1 for seq in raw_ids for t in seq if int(t) == self.audio_token_id
        )
        if n_audio_pads != len(audio_token_counts):
            raise ValueError(
                f"got {len(audio_token_counts)} audio clip(s) but input_ids carry "
                f"{n_audio_pads} <|audio_pad|> placeholder(s)."
            )

        counts_iter = iter(audio_token_counts)
        expanded = [self._expand_audio_pad_ids(seq, counts_iter) for seq in raw_ids]

        padded = self.tokenizer.pad(
            [{"input_ids": seq, "attention_mask": [1] * len(seq)} for seq in expanded],
            padding=kwargs.get("padding", False),
            return_attention_mask=True,
            return_tensors=None,
        )
        data = dict(base_out)
        data["input_ids"] = padded["input_ids"]
        data["attention_mask"] = padded["attention_mask"]
        if "mm_token_type_ids" in data:
            data["mm_token_type_ids"] = self.create_mm_token_type_ids(data["input_ids"])
        data.update(audio_features)
        return BatchFeature(
            data,
            tensor_type=return_tensors,
            skip_tensor_conversion=self.skip_tensor_conversion,
        )


__all__ = ["Qwen4OmniProcessor", "Qwen4VLProcessor"]
'''
    out = out.replace('__all__ = ["Qwen4VLProcessor"]', omni_addon.lstrip("\n"))
    return out


def resolve_base_model_dir(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(spec))


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Qwen4-35b-a3b-omni for oMLX.")
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Local snapshot directory or HF repo ID for mlx-community/Qwen4-35B-A3B-oQ8e-mtp.",
    )
    parser.add_argument("--aut-dir", type=Path, default=DEFAULT_AUT_DIR)
    parser.add_argument("--projector-dir", type=Path, default=DEFAULT_PROJECTOR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--skip-copy-base-shards", action="store_true", help="Reuse already-copied shards 1..13.")
    args = parser.parse_args()

    base_model_dir = resolve_base_model_dir(args.base_model)
    aut_dir: Path = args.aut_dir
    projector_dir: Path = args.projector_dir
    out_dir: Path = args.out_dir
    export_dir: Path = args.export_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== Packaging Qwen4-35b-a3b-omni -> {out_dir} ===")

    # 1. Build unified shard 14 (AuT 648M BF16 + Stage 1B SwiGLU projector 18.88M BF16)
    print("\n[1/5] Building audio shard model-00014-of-00014.safetensors (BF16)...")
    aut_weights = mx.load(str(aut_dir / "aut_encoder.safetensors"))
    proj_weights = mx.load(str(projector_dir / "projector.safetensors"))

    audio_shard: dict[str, mx.array] = {}
    proj_bf16_export: dict[str, mx.array] = {}

    for k, arr in aut_weights.items():
        if k in ("conv2d1.weight", "conv2d2.weight", "conv2d3.weight") and arr.ndim == 4:
            if arr.shape[2] == 3 and arr.shape[3] == 3 and arr.shape[1] != 3:
                arr = arr.transpose(0, 2, 3, 1)
        if mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(mx.bfloat16)
        audio_shard[f"audio_tower.{k}"] = arr

    for k, arr in proj_weights.items():
        if mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(mx.bfloat16)
        audio_shard[f"audio_projector.{k}"] = arr
        proj_bf16_export[k] = arr

    shard14_name = "model-00014-of-00014.safetensors"
    shard14_path = out_dir / shard14_name
    mx.save_safetensors(
        str(shard14_path),
        audio_shard,
        metadata={"format": "mlx", "model": "Qwen4-35b-a3b-omni", "stage": "stage1b_omni"},
    )
    shard14_bytes = shard14_path.stat().st_size
    print(
        f"      Saved {shard14_name}: {len(audio_shard)} tensors "
        f"({shard14_bytes / 1024**2:.1f} MB BF16)"
    )

    # Also save standalone ~36 MB BF16 projector for low-bandwidth Hugging Face upload
    export_proj_path = export_dir / "projector_bf16.safetensors"
    mx.save_safetensors(
        str(export_proj_path),
        proj_bf16_export,
        metadata={"format": "mlx", "model": "Qwen4-35b-a3b-omni", "stage": "stage1b_omni"},
    )
    shutil.copy2(projector_dir / "projector_config.json", export_dir / "projector_config.json")
    print(
        f"      Saved low-bandwidth BF16 projector export: {export_proj_path} "
        f"({export_proj_path.stat().st_size / 1024**2:.1f} MB)"
    )

    # 2. Copy base 13 Qwen4-35B-A3B-oQ8e-mtp shards -> model-00001..00013-of-00014.safetensors
    print("\n[2/5] Copying 13 base Qwen4-35B-A3B-oQ8e-mtp shards (self-contained model directory)...")
    base_index = json.loads((base_model_dir / "model.safetensors.index.json").read_text())
    shard_rename: dict[str, str] = {}
    total_bytes = shard14_bytes

    for i in range(1, 14):
        old_name = f"model-{i:05d}-of-00013.safetensors"
        new_name = f"model-{i:05d}-of-00014.safetensors"
        shard_rename[old_name] = new_name
        src_p = (base_model_dir / old_name).resolve()
        dst_p = out_dir / new_name
        if args.skip_copy_base_shards and dst_p.exists() and dst_p.stat().st_size == src_p.stat().st_size:
            print(f"      [{i:2d}/13] Reusing existing {new_name} ({dst_p.stat().st_size / 1024**3:.2f} GB)")
        else:
            t_s = time.perf_counter()
            shutil.copyfile(src_p, dst_p)
            dt = time.perf_counter() - t_s
            gb = dst_p.stat().st_size / 1024**3
            print(f"      [{i:2d}/13] Copied {new_name} ({gb:.2f} GB in {dt:.1f}s)")
        total_bytes += dst_p.stat().st_size

    new_weight_map: dict[str, str] = {}
    for k, old_shard in base_index["weight_map"].items():
        new_weight_map[k] = shard_rename.get(old_shard, old_shard)
    for k in audio_shard:
        new_weight_map[k] = shard14_name

    new_index = {
        "metadata": {
            **base_index.get("metadata", {}),
            "total_size": total_bytes,
            "format": "mlx",
        },
        "weight_map": new_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2) + "\n")
    print(
        f"      Wrote model.safetensors.index.json ({len(new_weight_map)} tensors, "
        f"{total_bytes / 1024**3:.2f} GB total)"
    )

    # 3. Copy tokenizer, vision/video preprocessor, and write patched encoding/processing/modeling
    print("\n[3/5] Writing tokenizer, processor, and self-contained modeling_qwen4_omni.py...")
    for fname in (
        "tiktoken.model",
        "tokenization_qwen4.py",
        "tokenizer_config.json",
        "qwen4_detector.py",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "oq_imatrix_report.json",
    ):
        src_f = (base_model_dir / fname).resolve()
        if src_f.exists():
            shutil.copyfile(src_f, out_dir / fname)

    shutil.copyfile(
        aut_dir / "preprocessor_config.json", out_dir / "audio_preprocessor_config.json"
    )

    enc_src = (base_model_dir / "encoding_qwen4.py").resolve().read_text(encoding="utf-8")
    (out_dir / "encoding_qwen4.py").write_text(patch_encoding_qwen4(enc_src), encoding="utf-8")

    proc_src = (base_model_dir / "processing_qwen4.py").resolve().read_text(encoding="utf-8")
    (out_dir / "processing_qwen4.py").write_text(build_processing_qwen4_omni(proc_src), encoding="utf-8")

    (out_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen4OmniProcessor",
                "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4OmniProcessor"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (out_dir / "modeling_qwen4_omni.py").write_text(MODELING_QWEN4_OMNI_PY, encoding="utf-8")

    # 4. Write config.json, capabilities.json, generation_config.json, README.md
    print("\n[4/5] Writing config.json with full capabilities metadata + model card...")
    base_cfg = json.loads((base_model_dir / "config.json").resolve().read_text(encoding="utf-8"))
    aut_cfg = json.loads((aut_dir / "audio_config.json").read_text(encoding="utf-8"))

    omni_cfg = dict(base_cfg)
    omni_cfg["model_type"] = "qwen4_omni"
    omni_cfg["model_file"] = "modeling_qwen4_omni.py"
    omni_cfg["architectures"] = [
        "Qwen4OmniForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ]
    omni_cfg["audio_token_id"] = 248076
    omni_cfg["audio_token_index"] = 248076
    omni_cfg["audio_start_token_id"] = 248070
    omni_cfg["audio_end_token_id"] = 248071
    omni_cfg["boa_token_id"] = 248070
    omni_cfg["eoa_token_id"] = 248071
    omni_cfg["audio_config"] = {
        "model_type": "qwen3_omni_moe_audio_encoder",
        "num_mel_bins": int(aut_cfg.get("num_mel_bins", 128)),
        "encoder_layers": int(aut_cfg.get("encoder_layers", 32)),
        "encoder_attention_heads": int(aut_cfg.get("encoder_attention_heads", 20)),
        "encoder_ffn_dim": int(aut_cfg.get("encoder_ffn_dim", 5120)),
        "d_model": int(aut_cfg.get("d_model", 1280)),
        "scale_embedding": bool(aut_cfg.get("scale_embedding", False)),
        "max_source_positions": int(aut_cfg.get("max_source_positions", 1500)),
        "n_window": int(aut_cfg.get("n_window", 50)),
        "output_dim": int(aut_cfg.get("output_dim", 2048)),
        "n_window_infer": int(aut_cfg.get("n_window_infer", 800)),
        "conv_chunksize": int(aut_cfg.get("conv_chunksize", 500)),
        "downsample_hidden_size": int(aut_cfg.get("downsample_hidden_size", 480)),
        "dtype": "bfloat16",
    }
    omni_cfg["audio_projector_config"] = {
        "in_dim": 2048,
        "hidden_dim": 3072,
        "out_dim": 2048,
        "activation": "swiglu",
        "dtype": "bfloat16",
    }
    omni_cfg["capabilities"] = CAPABILITIES_METADATA

    (out_dir / "config.json").write_text(json.dumps(omni_cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "capabilities.json").write_text(
        json.dumps(CAPABILITIES_METADATA, indent=2) + "\n", encoding="utf-8"
    )

    gen_cfg = json.loads((base_model_dir / "generation_config.json").resolve().read_text(encoding="utf-8"))
    gen_cfg["repetition_penalty"] = 1.08
    gen_cfg.setdefault("temperature", 0.4)
    gen_cfg.setdefault("top_p", 0.9)
    (out_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(README_MD, encoding="utf-8")

    # 5. Register recommended oMLX per-model settings (trust_remote_code=true, resident PLE, MTP=true)
    print("\n[5/5] Registering Qwen4-35b-a3b-omni settings in ~/.omlx/model_settings.json...")
    if OMLX_MODEL_SETTINGS.exists():
        ms = json.loads(OMLX_MODEL_SETTINGS.read_text(encoding="utf-8"))
        models_map = ms.setdefault("models", {})
        base_entry = dict(models_map.get("mlx-community--Qwen4-35B-A3B-oQ8e-mtp", {}))
        base_entry.update(
            {
                "qwen4_ple_ssd_offload": False,
                "mtp_enabled": True,
                "trust_remote_code": True,
                "embedding_audio_enabled": False,
            }
        )
        models_map["Qwen4-35b-a3b-omni"] = base_entry
        OMLX_MODEL_SETTINGS.write_text(json.dumps(ms, indent=2) + "\n", encoding="utf-8")
        print("      Updated ~/.omlx/model_settings.json (trust_remote_code=true, PLE=resident, MTP=true)")

    print(f"\n=== Packaging Complete in {time.perf_counter() - t0:.1f}s ===")
    print(f"oMLX Model Path: {out_dir}")
    print(f"Projector Export: {export_proj_path} ({export_proj_path.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
