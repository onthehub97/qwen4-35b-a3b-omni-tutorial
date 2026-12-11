# Models, Libraries & Training Data Catalog

Every base model, inference runtime, and Hugging Face dataset used to train and package **`Qwen4-35b-a3b-omni`** across **Stage 1A** and **Stage 1B**.

---

## 1. Base Models & Runtimes

| Component | Hugging Face / GitHub Link | Details & Role |
|---|---|---|
| **Frozen Backbone (MLX 8-bit)** | [`mlx-community/Qwen4-35B-A3B-oQ8e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) | 40-layer Qwen4-35B-A3B (`30` GatedDeltaNet + `10` Qwen Sparse Attention + `20.5B` PLE N-gram table + `27L` ViT + Lightning MTP), `hidden_size=2048`, `1M` context. Frozen during both training stages and served as local `oMLX` teacher for Stage 1B on-policy distillation. |
| **Upstream Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Upstream BF16 Qwen4-35B-A3B checkpoint. |
| **Frozen Audio Encoder (AuT)** | [`Qwen/Qwen3-Omni-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | Extracted `thinker.audio_tower.*` from shard `model-00001-of-00015.safetensors` via [`scripts/extract_aut_encoder.py`](scripts/extract_aut_encoder.py) (`525` tensors, `647.93M` params, `32` layers, `d_model=1280`, `output_dim=2048`, `128` mel bins @ `12.5 Hz`). Chosen over ASR-only encoders to preserve prosody, emotion, non-verbals, music, and telephony tones. |
| **Local Serving & MLX Runtime** | [`jundot/omlx`](https://github.com/jundot/omlx) · [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) · [`Blaizzy/mlx-audio`](https://github.com/Blaizzy/mlx-audio) | Apple Silicon MLX inference/training runtime (`mlx 0.32.5`, `mlx-vlm 0.8.1`, `mlx-audio`). |

---

## 2. Stage 1A Datasets — English ASR + Vocal Emotion Alignment

Prepared by [`scripts/prep_stage1a_en.py`](scripts/prep_stage1a_en.py) (**47,750 train clips / 117.2 hrs** + **660 speaker-disjoint eval clips**; 16 kHz mono FLAC).

| Dataset | Hugging Face Link | Train Clips | Eval Clips | Split / Hygiene Notes |
|---|---|---:|---:|---|
| **LibriSpeech ASR** | [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) | 28,535 | 200 | `train.clean.100` (all 14 shards) with **25% narrowband 8 kHz telephony + noise augmentation**; held-out `100` `test.clean` + `100` `test.other` |
| **Expresso** | [`ylacombe/expresso`](https://huggingface.co/datasets/ylacombe/expresso) | 11,476 | 100 | `read/train` expressive styles (`happy`, `sad`, `confused`, `laughing`, `whisper`, `enunciated`, `default`); raw sub-styles cleaned via `CLEAN_EMOTION_MAP` in Stage 1B |
| **CREMA-D** | [`cfahlgren1/crema-d`](https://huggingface.co/datasets/cfahlgren1/crema-d) | 6,539 | 120 | **Speaker-disjoint:** Actors `1001–1080` train, Actors `1081–1091` unseen eval (6-class emotion: `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`) |
| **RAVDESS** | [`xbgoose/ravdess`](https://huggingface.co/datasets/xbgoose/ravdess) | 1,200 | 240 | **Speaker-disjoint:** Actors `1–20` train, Actors `21–24` unseen eval (8-class emotion + normal/strong intensity) |

---

## 3. Stage 1B Datasets — Omni, Call-Center & Emotion-Aware Voice Agent

Combined into a balanced **51,367 train + 400 stratified eval** mix by [`scripts/mix_stage1b_dataset.py`](scripts/mix_stage1b_dataset.py). Natural human recordings were strongly prioritized over synthetic audio; synthesis was restricted to mathematically exact ITU-T telephony tones and controlled packet-drop corruption of real speech.

### Pillar 1 — On-Policy Emotion- & Pace-Aware Voice-Agent Distillation (`17,998` train / `35.0%`)
- **Built by:** [`scripts/build_stage1b_distill_manifest.py`](scripts/build_stage1b_distill_manifest.py) + [`scripts/distill_m3_ultra.py`](scripts/distill_m3_ultra.py)
- **Audio source:** Reuses existing precomputed Stage 1A real human AuT shards (`Expresso`, `CREMA-D`, `RAVDESS`, `LibriSpeech`) — zero re-encoding.
- **Teacher:** Frozen local `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` via `oMLX` (`14,040` single-turn + `3,960` multi-turn/tool-context examples, plus `120` eval examples).

### Pillar 2 — Call-Center, Turn-Taking, Disfluency & Telephony Tones (`13,900` train / `27.1%`)
Prepared by [`scripts/prep_stage1b_callcenter.py`](scripts/prep_stage1b_callcenter.py) (`26.3 hrs`, `640` eval clips).

| Dataset | Hugging Face Link | Train | Eval | Capability Taught |
|---|---|---:|---:|---|
| **Pipecat Smart-Turn v3.2** | [`pipecat-ai/smart-turn-data-v3.2-train`](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) · [`v3.2-test`](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test) | 3,000 | 120 | Natural human turn-taking (`language == "eng"` AND `synthetic == False` only) → `<turn_status status="complete\|incomplete" />` + `<wait />` |
| **DisfluencySpeech** | [`amaai-lab/DisfluencySpeech`](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) | 2,500 | 100 | Real English conversational fillers, hesitations, false starts, and laughter flags + clean intended transcript |
| **Vystadial Telephony EN** | [`BrunoHays/vystadial-telephony-en`](https://huggingface.co/datasets/BrunoHays/vystadial-telephony-en) | 2,000 | 80 | Real narrowband phone-call booking dialogues + speaking pace |
| **AMI Meeting Corpus (`sdm`)** | [`edinburghcstr/ami`](https://huggingface.co/datasets/edinburghcstr/ami) | 1,800 | 80 | Real far-field Single Distant Microphone noisy/echoey room speech + speaking pace |
| **Telephony AMD Dataset** | [`AbijahKaj/telephony-amd-dataset`](https://huggingface.co/datasets/AbijahKaj/telephony-amd-dataset) | 1,800 | 80 | Real telephony Answering Machine Detection (`human`, `voicemail`, `ivr`, `answering_machine`) |
| **Noisy-Scene Speech** | Real Stage 1A speech + [`OpenSound/AudioCaps`](https://huggingface.co/datasets/OpenSound/AudioCaps) | 1,000 | 40 | Real speech mixed with real ambient scenes (`0–10 dB` SNR) → background scene description + transcript |
| **Broken-Line Recovery** | Real Stage 1A speech + packet-drop/static corruption | 800 | 40 | Unintelligible audio recovery (`<audio_quality status="unintelligible" />` → politely asks caller to repeat) |
| **ITU-T Telephony & DTMF Tones** | Exact ITU-T Q.23 / US / UK / EU signal synthesis (+ real speech before voicemail beeps) | 1,000 | 100 | `dial_tone`, `ringback`, `busy_signal` (`<hangup reason="busy" />`), `voicemail_beep`, and `dtmf` keypad detection |

### Pillar 3 — Stage 1A ASR & Emotion Experience Replay (`10,000` train / `19.5%`)
- `6,500` LibriSpeech + `3,500` Expresso/CREMA-D/RAVDESS replayed from Stage 1A to prevent catastrophic forgetting.

### Pillar 4 — General Audio, Non-Verbals, Music & Audio Q&A (`9,469` train / `18.4%`)
Prepared by [`scripts/prep_stage1b_general_audio.py`](scripts/prep_stage1b_general_audio.py) (`21.5 hrs`, `450` eval clips).

| Dataset | Hugging Face Link | Train | Eval | Capability Taught |
|---|---|---:|---:|---|
| **AudioCaps** | [`OpenSound/AudioCaps`](https://huggingface.co/datasets/OpenSound/AudioCaps) | 3,500 | 100 | Environmental soundscapes & acoustic scene captioning |
| **VocalSound** | [`lmms-lab-audio/vocalsound`](https://huggingface.co/datasets/lmms-lab-audio/vocalsound) | 3,200 | 150 | 6-class non-verbal vocalizations (`laughter`, `sigh`, `cough`, `throat clearing`, `sneeze`, `sniff`) |
| **MusicCaps** | [`mahendra0203/musiccaps_processed_full`](https://huggingface.co/datasets/mahendra0203/musiccaps_processed_full) | 2,500 | 100 | Music genre, instrumentation, tempo, and mood understanding |
| **ClothoAQA** | [`lmms-lab-audio/ClothoAQA`](https://huggingface.co/datasets/lmms-lab-audio/ClothoAQA) | 269 | 100 | Grounded open-ended audio question answering |

---

## 4. Licensing & Attribution Notes

- Upstream datasets retain their original licenses (CC-BY-4.0 for LibriSpeech, AMI, Expresso, RAVDESS; Open Database License for CREMA-D; Apache-2.0 / research licenses for AudioCaps, VocalSound, MusicCaps, ClothoAQA, Smart-Turn, DisfluencySpeech, Vystadial, Telephony AMD). Always review individual Hugging Face dataset cards before commercial redistribution of raw audio.
- Trained projector weights (`36.0 MB` BF16) are derivative of Qwen4-35B-A3B and Qwen3-Omni (Apache-2.0).
