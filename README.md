# Qwen4-35B-A3B-Omni

Audio-understanding extension for [**`Qwen4-35B-A3B`**](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) built on Apple Silicon MLX by grafting the frozen [**`Qwen3-Omni` Audio Transformer (AuT)**](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) (`647.9M` params, 32 layers, `12.5 Hz`) through a **18.88M-parameter (`36.0 MB` BF16) SwiGLU audio projector**.

Because the `35B` MoE backbone (including its `1M`-context hybrid GatedDeltaNet + Qwen Sparse Attention stack, `27L` vision encoder, `20.5B` PLE N-gram table, and Lightning MTP speculative head) and the `648M` AuT audio encoder remain **100% frozen**, the entire multimodal upgrade trains in **~18 hours on a single Apple Silicon workstation** and ships as either:
- A standalone **`36.0 MB` BF16 projector** (`projector_bf16.safetensors`), or
- A drop-in, self-contained **`oMLX` model package** (`Qwen4-35b-a3b-omni`) supporting text, vision, video, audio understanding, structured call-center tags, and tool calling.

---

## Architecture

```mermaid
flowchart LR
    A["16 kHz Mono Audio"] --> B["128-bin Log-Mel<br/>100 Hz"]
    B --> C["Frozen AuT Encoder<br/>Qwen3-Omni · 647.9M BF16<br/>Conv2D 8x + 32L Transformer<br/>12.5 Hz · dim 2048"]
    C --> D["Trainable SwiGLU Projector<br/>18.88M BF16 (36.0 MB)<br/>RMSNorm → 2048→3072→2048"]
    D --> E["Frozen Qwen4-35B-A3B-oQ8e-mtp<br/>40L Hybrid GDN+QSA + 27L ViT + MTP<br/>1M Context · Text/Vision/Audio"]
    E --> F["Transcripts, Structured Tags,<br/>Tool Calls & Voice-Agent Replies"]
```

---

## Documentation & Guides

- **[Foundational ML Tutorial (`ML_FOUNDATIONS_TUTORIAL.md`)](ML_FOUNDATIONS_TUTORIAL.md)** — End-to-end introduction to modern multimodal machine learning grounded in this exact codebase (audio DSP, Mel spectrograms, Transformers, SwiGLU projectors, LoRA/frozen-backbone transfer learning, AdamW, cosine schedules, loss masking, on-policy distillation, experience replay, quantization, and `oMLX` packaging).
- **[Models, Libraries & Training Data Catalog (`DATASETS_AND_MODELS.md`)](DATASETS_AND_MODELS.md)** — Complete table of Hugging Face links, clip counts, split hygiene, and licenses for every base model and all 13 training datasets.
- **[Training Configuration (`configs/stage1_mlx.yaml`)](configs/stage1_mlx.yaml)** — Reference hyperparameters and two-stage training recipe.
- **[Model Capabilities Metadata (`configs/capabilities.json`)](configs/capabilities.json)** — Structured capability manifest embedded in the packaged `oMLX` model.

---

## Two-Stage Training Summary

| Stage | Goal | Training Mix | Steps | Wall Time | Eval Loss |
|---|---|---|---:|---:|---:|
| **Stage 1A** | English ASR + vocal emotion alignment | `47,750` clips (`117.2 hrs`: LibriSpeech + 25% telephony aug, Expresso, CREMA-D, RAVDESS) | `2,984` | `7h 24m` | `0.1662` |
| **Stage 1B** | Call-center, voice-agent distillation, non-verbals, general audio & music | `51,367` clips (35.0% on-policy distillation · 27.1% call-center/tones · 19.5% Stage 1A replay · 18.4% general audio/music) | `3,210` | `10h 13m` | `0.4431` |

### Stage 1B Evaluation Scorecard (`380` clips across 18 sources)

Full machine-readable metrics: [`evals/stage1b_summary.json`](evals/stage1b_summary.json).

| Benchmark | Metric | Stage 1B Result | Notes |
|---|---|---:|---|
| **Pipecat Smart-Turn v3.2** | Turn-completion accuracy | **95.0%** (`19/20`) | Natural human English recordings only |
| **ITU-T Telephony & DTMF Tones** | Tone-type classification | **100.0%** (`40/40`) | `dial_tone`, `ringback`, `busy_signal`, `voicemail_beep`, `dtmf` |
| **Broken-Line Recovery** | Unintelligible audio recovery | **100.0%** (`20/20`) | Emits `<audio_quality status="unintelligible" />` and asks caller to repeat |
| **Telephony AMD** | 4-class endpoint accuracy | **85.0%** (`17/20`) | `human`, `voicemail`, `ivr`, `answering_machine` |
| **VocalSound Non-Verbals** | 6-class vocalization accuracy | **85.0%** (`17/20`) | `laughter`, `sigh`, `cough`, `throat clearing`, `sneeze`, `sniff` |
| **Voice-Agent Distillation Eval** | Emotion + pace tag accuracy | **85.0%** (`17/20`) | On-policy emotion-aware responses |
| **Expresso Emotion** | Expressive style accuracy | **95.0%** (`19/20`) | Cleaned canonical styles |
| **RAVDESS (Unseen Speakers)** | 8-class emotion / WER | **70.0%** / **0.00% WER** | Speaker-disjoint actors `21–24` |
| **CREMA-D (Unseen Speakers)** | 6-class emotion / WER | **65.0%** / **1.94% WER** | Speaker-disjoint actors `1081–1091` |
| **Vystadial Telephony EN** | Narrowband phone WER | **5.71% WER** | Real narrowband phone calls |
| **DisfluencySpeech** | Clean intended transcript WER | **14.89% WER** | Conversational fillers & self-corrections |
| **LibriSpeech `test.other` / `test.clean`** | ASR WER | **11.03%** / **11.75% WER** | Preserved via 19.5% Stage 1A replay |
| **ClothoAQA** | Audio Q&A F1 | **85.0%** | Grounded open-ended audio Q&A |

> **Note on DTMF:** The AuT encoder detects DTMF presence vs. speech/progress tones at `100%` accuracy. For exact multi-digit keypad decoding in production telephony, pair with SIP RFC 2833/4733 out-of-band events or a Goertzel DSP filter.

---

## Repository Structure

```text
qwen4-35b-a3b-omni/
├── README.md                              # Project overview & benchmark scorecard
├── ML_FOUNDATIONS_TUTORIAL.md             # Foundational ML tutorial covering Stages 1A & 1B
├── DATASETS_AND_MODELS.md                 # Full Hugging Face catalog for models & 13 datasets
├── LICENSE                                # Apache-2.0 license
├── requirements-prep.txt                  # Python dependencies for data preparation
├── configs/
│   ├── stage1_mlx.yaml                    # Stage 1A & 1B MLX training configuration
│   └── capabilities.json                  # oMLX model capabilities manifest
├── evals/
│   └── stage1b_summary.json               # Stage 1B 18-source evaluation metrics
├── src/
│   ├── mlx_aut_encoder.py                 # Pure MLX port of Qwen3-Omni AuT + SwiGLU projector
│   └── train_mlx_stage1.py                # Frozen-backbone MLX trainer (Stage 1A & Stage 1B)
└── scripts/
    ├── extract_aut_encoder.py             # Extracts thinker.audio_tower.* from Qwen3-Omni shard 1
    ├── prep_stage1a_en.py                 # Prepares Stage 1A ASR + emotion FLAC dataset
    ├── prep_stage1b_general_audio.py      # Prepares AudioCaps, VocalSound, MusicCaps, ClothoAQA
    ├── prep_stage1b_callcenter.py         # Prepares Smart-Turn, Disfluency, Vystadial, AMI, AMD, tones
    ├── precompute_aut_shards.py           # Precomputes BF16 AuT feature shards (12.5 Hz)
    ├── build_stage1b_distill_manifest.py  # Builds teacher distillation prompts from Stage 1A shards
    ├── distill_m3_ultra.py                # Concurrent on-policy distillation client against oMLX
    ├── mix_stage1b_dataset.py             # Assembles the balanced 4-pillar Stage 1B dataset
    ├── run_stage1a.sh                     # Launches Stage 1A training
    ├── run_stage1b.sh                     # Launches Stage 1B training from Stage 1A checkpoint
    ├── eval_audio_sample.py               # Stage 1A ASR + emotion evaluation script
    ├── eval_stage1b_omni.py               # Stage 1B 18-source evaluation script
    ├── package_omlx_model.py              # Packages full Qwen4-35b-a3b-omni model for oMLX
    ├── verify_omlx_package.py             # End-to-end discovery, shard-load, audio & text smoke test
    └── bench_mlx_qwen4.py                 # Frozen-backbone + projector memory & throughput benchmark
```

---

## Quick Start

### 1. Environment Setup

Create a lightweight virtual environment for dataset preparation and point `MLX_PYTHON` to your Apple Silicon MLX / `oMLX` Python interpreter:

```bash
python3 -m venv .venv-prep
source .venv-prep/bin/activate
pip install -r requirements-prep.txt

# Point to your Apple Silicon MLX environment (mlx, mlx-vlm, mlx-audio)
export MLX_PYTHON="${MLX_PYTHON:-omlx-cluster-python}"
# Optional: point to a local snapshot of mlx-community/Qwen4-35B-A3B-oQ8e-mtp
export QWEN4_BACKBONE_PATH="mlx-community/Qwen4-35B-A3B-oQ8e-mtp"
```

### 2. Extract the Frozen AuT Encoder

Downloads only shard 1 of [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) and extracts the `647.9M` audio tower to `checkpoints/aut_encoder/`:

```bash
"$MLX_PYTHON" scripts/extract_aut_encoder.py
```

### 3. Stage 1A — English ASR & Emotion Alignment

```bash
# 1. Download & normalize Stage 1A datasets (16 kHz mono FLAC)
python3 scripts/prep_stage1a_en.py --cleanup-hf-cache

# 2. Precompute frozen AuT BF16 feature shards (one-time pass for train + eval)
"$MLX_PYTHON" scripts/precompute_aut_shards.py \
  --data-dir data/stage1a_en \
  --shard-size 1000

# 3. Train Stage 1A SwiGLU projector
bash scripts/run_stage1a.sh

# 4. Evaluate Stage 1A
"$MLX_PYTHON" scripts/eval_audio_sample.py \
  --projector checkpoints/stage1a_en/best \
  --eval-jsonl data/stage1a_en/eval_aut.jsonl \
  --max-eval 100
```

### 4. Stage 1B — Call-Center, Voice-Agent & General Audio

```bash
# 1. Prepare Pillar 4 (general audio/music/non-verbals) & Pillar 2 (call-center/tones)
python3 scripts/prep_stage1b_general_audio.py --cleanup-hf-cache
python3 scripts/prep_stage1b_callcenter.py --cleanup-hf-cache

# 2. Build teacher distillation prompts from existing Stage 1A AuT shards
python3 scripts/build_stage1b_distill_manifest.py

# 3. Precompute Stage 1B shards, run on-policy distillation against oMLX, mix 4 pillars, and train Stage 1B
bash scripts/run_stage1b.sh

# 4. Run 18-source Stage 1B evaluation
"$MLX_PYTHON" scripts/eval_stage1b_omni.py \
  --projector checkpoints/stage1b_omni/best \
  --per-source 20
```

### 5. Package & Verify for `oMLX`

Packages the full multimodal `Qwen4-35b-a3b-omni` model directory (`config.json`, `capabilities.json`, self-contained `modeling_qwen4_omni.py`, `processing_qwen4.py`, `encoding_qwen4.py`, and 14 safetensors shards) plus the standalone `36.0 MB` BF16 projector export, and verifies discovery, shard loading, audio inference, and text inference:

```bash
"$MLX_PYTHON" scripts/package_omlx_model.py \
  --projector-dir checkpoints/stage1b_omni/best
"$MLX_PYTHON" scripts/verify_omlx_package.py
```

---

## License

Code, training scripts, configurations, and tutorial documentation in this repository are released under the [Apache License 2.0](LICENSE). Upstream models and datasets retain their respective licenses; see [`DATASETS_AND_MODELS.md`](DATASETS_AND_MODELS.md) for details.
