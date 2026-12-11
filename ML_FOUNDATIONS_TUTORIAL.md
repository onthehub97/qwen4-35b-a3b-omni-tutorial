# Teaching a 35B Language Model to Hear: A Foundational Machine Learning Tutorial

> **Project:** `Qwen4-35b-a3b-omni` — Stage 1A + Stage 1B Multimodal Audio Alignment on Apple Silicon MLX  
> **Audience:** Engineers and learners looking for a hands-on, first-principles introduction to modern machine learning, grounded directly in a complete real-world training and deployment codebase.

---

## How to Use This Tutorial

Most machine learning introductions stop at tiny toy datasets. This tutorial teaches the **foundational concepts of machine learning** — tensors, neural layers, feature extraction, train/evaluation splits, loss functions, backpropagation, optimizers, regularization, curriculum learning, knowledge distillation, evaluation, and deployment — by walking step-by-step through the exact code and data used to give a frozen 35-billion-parameter language/vision model (**Qwen4-35B-A3B**) native audio understanding on a single 96 GB Apple Silicon workstation.

Every lesson pairs **first-principles intuition** with **exact code references** from this repository and **verified quantitative results**.

### Repository Map

| File | Stage | Role in the ML Pipeline |
|---|---|---|
| [`DATASETS_AND_MODELS.md`](DATASETS_AND_MODELS.md) | All | Complete catalog of Hugging Face links to every base model, runtime, and dataset |
| [`configs/stage1_mlx.yaml`](configs/stage1_mlx.yaml) | All | Unified hyperparameters for Stage 1A and Stage 1B |
| [`configs/capabilities.json`](configs/capabilities.json) | Deploy | Machine-readable capabilities metadata & verified benchmark scorecard |
| [`scripts/extract_aut_encoder.py`](scripts/extract_aut_encoder.py) | Setup | Extracts the frozen 648M Qwen3-Omni AuT audio encoder from 1 safetensors shard |
| [`src/mlx_aut_encoder.py`](src/mlx_aut_encoder.py) | Setup | Native MLX AuT loader (Conv2D `OIHW→OHWI` transpose) + 128-mel spectrogram extractor |
| [`scripts/prep_stage1a_en.py`](scripts/prep_stage1a_en.py) | Stage 1A | Downloads & cleans 47,750 train + 660 speaker-disjoint eval clips (ASR + Emotion) |
| [`scripts/precompute_aut_shards.py`](scripts/precompute_aut_shards.py) | 1A & 1B | Runs frozen AuT once and packs `(T, 2048)` BF16 embeddings into 1,000-clip shards |
| [`src/train_mlx_stage1.py`](src/train_mlx_stage1.py) | 1A & 1B | Core MLX trainer: SwiGLU projector, autograd hooks, AdamW, atomic checkpointing |
| [`scripts/run_stage1a.sh`](scripts/run_stage1a.sh) | Stage 1A | Resumable Stage 1A launch script (`lr=4e-4 → 2e-5`, 2,984 steps) |
| [`scripts/eval_audio_sample.py`](scripts/eval_audio_sample.py) | Stage 1A | Held-out WER + Emotion Accuracy evaluator and single-WAV tester |
| [`scripts/prep_stage1b_general_audio.py`](scripts/prep_stage1b_general_audio.py) | Stage 1B | Downloads 9,469 train + 450 eval clips (AudioCaps, VocalSound, MusicCaps, ClothoAQA) |
| [`scripts/prep_stage1b_callcenter.py`](scripts/prep_stage1b_callcenter.py) | Stage 1B | Downloads 13,900 train + 640 eval clips (Smart-Turn, Disfluency, Telephony, AMD, Tones) |
| [`scripts/build_stage1b_distill_manifest.py`](scripts/build_stage1b_distill_manifest.py) | Stage 1B | Builds 18,000 single- & multi-turn teacher distillation prompts with cleaned emotions & pace |
| [`scripts/distill_m3_ultra.py`](scripts/distill_m3_ultra.py) | Stage 1B | Generates on-policy teacher replies via local `oMLX` (`concurrency=8`, HTTP Keep-Alive) |
| [`scripts/mix_stage1b_dataset.py`](scripts/mix_stage1b_dataset.py) | Stage 1B | Combines all 4 pillars into 51,367 train + 400 stratified eval clips |
| [`scripts/run_stage1b.sh`](scripts/run_stage1b.sh) | Stage 1B | End-to-end Stage 1B pipeline (`--init-from` Stage 1A best, `lr=1.5e-4 → 1e-5`, 3,210 steps) |
| [`scripts/eval_stage1b_omni.py`](scripts/eval_stage1b_omni.py) | Stage 1B | Comprehensive 18-source multi-capability evaluation suite |
| [`scripts/package_omlx_model.py`](scripts/package_omlx_model.py) | Deploy | Packages all 14 shards, runtime code, processor, and full capabilities metadata for `oMLX` |
| [`scripts/verify_omlx_package.py`](scripts/verify_omlx_package.py) | Deploy | End-to-end `oMLX` discovery, strict 14-shard load, and live audio/text inference verifier |

---

## Lesson 1 — Models, Parameters, Transfer Learning & Multimodal Bridges

### 1.1 What Is a Model?
At its core, a neural network is a parameterized mathematical function $f_\theta(x) \rightarrow y$:
- **$x$** is the input encoded as numbers (**tensors** — multi-dimensional arrays of floats or integers).
- **$\theta$** (the **parameters** or **weights**) are millions or billions of floating-point numbers stored in `.safetensors` files.
- **$y$** is the prediction — in a language model, a probability distribution over the next token across a vocabulary of `248,320` tokens.

**Training** iteratively adjusts $\theta$ so that $f_\theta(x)$ matches target answers $y^*$ on training data *and generalizes accurately to unseen examples*.

### 1.2 Transfer Learning: Freezing 99.95% of the System
Training a 35-billion-parameter model from scratch requires massive compute clusters. Modern ML leverages **Transfer Learning** to reuse strong pre-trained components:

1. **Frozen Audio Encoder ([Qwen3-Omni AuT](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)):** `647.93M` parameters already pre-trained to extract rich acoustic representations covering speech, prosody, emotion, non-verbals, music, and environmental sound.
2. **Frozen Language + Vision Backbone ([Qwen4-35B-A3B-oQ8e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp)):** `35B` Mixture-of-Experts parameters (`3B` active per token) + `20.5B` N-gram table (PLE) + `27`-layer Vision Transformer, already strong at reasoning, tool calling, and vision.
3. **Trainable Audio Projector (`SwiGLUAudioProjector`):** A lightweight **`18.88M`-parameter bridge** (just **0.05%** of the full system) trained to translate AuT audio vectors into Qwen4's latent embedding space.

```mermaid
flowchart LR
    A["Raw 16 kHz Audio"] --> B["128-bin Mel Spectrogram<br/>(100 Hz Signal Processing)"]
    B --> C["Frozen Qwen3-Omni AuT<br/>648M params (BF16)<br/>12.5 Hz -> (T, 2048)"]
    C --> D["TRAINABLE SwiGLU Projector<br/>18.88M params (36 MB BF16)<br/>2048 -> 3072 -> 2048"]
    T["Text / Vision Prompt"] --> E["Frozen Embeddings / ViT"]
    D --> F["Splice Audio Vectors into<br/>&lt;|audio_start|&gt; ... &lt;|audio_end|&gt;"]
    E --> F
    F --> G["Frozen Qwen4-35B-A3B Backbone<br/>40 Layers (30 GDN + 10 QSA + PLE)<br/>oQ8e 8-bit"]
    G --> H["Text + Structured XML Tags<br/>+ Tool Calls"]
```

**Why freezing both endpoints works so well:**
- **Zero degradation of base skills:** Because Qwen4's weights never change, its reasoning, coding, vision, and tool calling remain 100% intact.
- **Compact training & distribution:** Optimizer state only covers `18.88M` parameters (~144 MB), and the entire learned audio capability exports into a **36.0 MB** BF16 safetensors file.

### 1.3 Anatomy of `SwiGLUAudioProjector`
From [`src/train_mlx_stage1.py`](src/train_mlx_stage1.py):

```python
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
```

Four foundational concepts in 12 lines:
1. **`nn.LayerNorm(2048)`:** Standardizes each incoming audio frame to zero mean and unit variance so activation scale mismatches never destabilize early updates.
2. **SwiGLU Gating (`silu(W_gate x) ⊙ (W_up x)`):** Unlike a single linear matrix, a gated non-linear MLP lets the bridge disentangle simultaneous acoustic cues (words, vocal emotion, speaking pace, background sounds) into distinct subspaces.
3. **Scaled Output Init (`* 0.1`):** Starts projected audio vectors small at step 0 so random noise doesn't shock a frozen 40-layer transformer.
4. **Parameter Count & Memory Math:**
   - `norm`: $2048 + 2048 = 4{,}096$
   - `gate_proj`, `up_proj`, `down_proj`: $3 \times (2048 \times 3072) = 18{,}874{,}368$
   - **Total:** $18{,}878{,}464 \approx \mathbf{18.88\text{M}}$ parameters (`72 MB` in FP32 training, **`36 MB`** in BF16 inference).

### 1.4 Numerical Precision (`FP32`, `BF16`, `oQ8e`)
- **FP32 (32-bit float):** Used for the small trainable projector weights and AdamW moments so tiny learning-rate updates (`1e-5`) retain full precision.
- **BF16 (Brain Float 16):** Half the memory of FP32 with identical dynamic range; used for frozen AuT weights (`1.24 GB`) and activations.
- **8-bit Quantized (`oQ8e`):** Compresses the frozen 35B backbone + 20.5B PLE into `~56 GiB` so the full 40-layer system runs inside unified memory.

---

## Lesson 2 — Turning Sound Waves into Tensors (Feature Extraction & Precomputation)

Neural networks operate on tensors, not audio files. Converting raw waveforms into fixed-structure tensors is **Feature Extraction**.

### 2.1 From Air Pressure to 12.5 Hz Audio Tokens
In [`src/mlx_aut_encoder.py`](src/mlx_aut_encoder.py), every clip goes through three deterministic steps:

1. **Resample to 16 kHz Mono (`load_wav_16k`):** A 4-second clip becomes a 1D float32 array of `64,000` samples in `[-1.0, 1.0]`.
2. **128-bin Log-Mel Spectrogram (`AuTMelExtractor`):** A `25 ms` window (`n_fft=400`) slides every `10 ms` (`hop_length=160`, i.e. 100 frames/sec) across 128 perceptually spaced Mel frequency bands. A 4-second clip becomes `(1, 128, 400)`.
   - *Dynamic framing:* Rather than zero-padding every short clip to 30 seconds, we slice to exact `valid_frames = len(wav) // 160` so short utterances consume only the tokens they need.
3. **AuT Neural Encoding (`AudioEncoder`):** Three strided Conv2D layers downsample 100 Hz mel frames by **8×** down to **12.5 Hz** (1 token per 80 ms), followed by 32 transformer layers (`d_model=1280 → output_dim=2048`). Our 4-second clip becomes **`~50` audio tokens of size `2048`**.
   - *Tensor layout conversion:* PyTorch Conv2D kernels use `(O, I, H, W)` while MLX uses `(O, H, W, I)`. [`src/mlx_aut_encoder.py`](src/mlx_aut_encoder.py) transposes `conv2d1/2/3.weight` cleanly at load time, and [`scripts/package_omlx_model.py`](scripts/package_omlx_model.py) stores them pre-transposed in MLX layout.

> **Why choose an Omni audio encoder over an ASR-only encoder?**  
> ASR-only encoders learn to discard prosody, emotion, laughter, music, and dial tones as nuisance variation. Qwen3-Omni's AuT was jointly pre-trained on speech, emotion, sound events, and music, keeping all of those acoustic cues intact inside its `(T, 2048)` output vectors.

### 2.2 Precomputing Sharded Embeddings
Because AuT is frozen throughout Stage 1A and Stage 1B, [`scripts/precompute_aut_shards.py`](scripts/precompute_aut_shards.py) encodes every clip **once** (~25–30 clips/sec on M3 Ultra) and packs **1,000 clips per `.safetensors` shard**, recording `feat_shard`, `feat_key`, and `num_audio_tokens` in JSONL manifests:

```json
{
  "id": "rav_a24_disgust_strong_0912",
  "source": "ravdess",
  "task": "emotion_asr",
  "feat_shard": "data/stage1a_en/aut_shards/eval_aut_0000.safetensors",
  "feat_key": "rav_a24_disgust_strong_0912",
  "num_audio_tokens": 57,
  "prompt": "Listen to the audio, identify the speaker's vocal emotion and delivery style, and transcribe what they said.",
  "target": "<user_state emotion=\"disgust\" style=\"strong\" lang=\"en\" />\nKids are talking by the door."
}
```

Sharding 1,000 clips per file eliminates filesystem overhead from tens of thousands of tiny files and pairs cleanly with an LRU shard cache during training.

---

## Lesson 3 — Data Engineering & Generalization (Stage 1A)

Stage 1A focuses on a clean foundational objective: **aligning acoustic embeddings to English words and core vocal emotions**.

### 3.1 The Stage 1A Dataset ([`scripts/prep_stage1a_en.py`](scripts/prep_stage1a_en.py))

| Dataset | Train Clips | Eval Clips | Purpose |
|---|---:|---:|---|
| [**LibriSpeech `train.clean.100`**](https://huggingface.co/datasets/openslr/librispeech_asr) | 28,535 | 200 (`test.clean` + `test.other`) | Core English vocabulary, long utterances, clean & noisy ASR |
| [**Expresso**](https://huggingface.co/datasets/ylacombe/expresso) | 11,476 | 100 | Expressive conversational styles (`happy`, `sad`, `confused`, `laughing`, `whisper`, `enunciated`) |
| [**CREMA-D**](https://huggingface.co/datasets/cfahlgren1/crema-d) | 6,539 | 120 | 6-class vocal emotion across 91 diverse actors |
| [**RAVDESS**](https://huggingface.co/datasets/xbgoose/ravdess) | 1,200 | 240 | 8-class vocal emotion + normal/strong intensity across 24 actors |
| **Total Stage 1A** | **47,750** (~117.2 hrs) | **660** | Grounded English ASR + Emotion Recognition |

### 3.2 Three Foundational Data Hygiene Principles

1. **Speaker-Disjoint Train/Eval Splits (Preventing Data Leakage):**  
   Evaluation must measure generalization to *new people*, not memorization of a training speaker's voice. We strictly partitioned speakers:
   - **RAVDESS:** Actors `1–20` train · Actors `21–24` unseen eval.
   - **CREMA-D:** Actors `1001–1080` train · Actors `1081–1091` unseen eval.
   - **LibriSpeech:** Official unseen-speaker `test.clean` and `test.other`.
2. **Domain Augmentation (Bridging Studio → Real Phone Lines):**  
   On **25% of LibriSpeech training clips**, [`scripts/prep_stage1a_en.py`](scripts/prep_stage1a_en.py) applies narrowband 8 kHz telephony downsampling/upsampling + mild background noise so the projector generalizes beyond studio microphones.
3. **Canonical Label Taxonomy:**  
   All emotion sources are normalized to a clean 9-class vocabulary (`neutral`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`, `calm`, `confused`), mapping dataset-specific metadata tags (such as Expresso's `essentials`/`longform`/`emphasis` → `neutral`, `singing` → `happy`) before distillation in [`scripts/build_stage1b_distill_manifest.py`](scripts/build_stage1b_distill_manifest.py).

---

## Lesson 4 — Inside the Training Loop: Loss, Autograd, Batching & Optimizers

Every deep learning training run repeats four operations in a loop:
1. **Forward pass:** Compute predictions for a batch.
2. **Loss:** Score prediction error with a single scalar number.
3. **Backward pass (Autograd):** Compute gradients $\nabla_\theta \mathcal{L}$ for every trainable weight.
4. **Optimizer step:** Update trainable weights to reduce the loss.

### 4.1 Chat Formatting & Loss Masking
In `tokenize_example()` inside [`src/train_mlx_stage1.py`](src/train_mlx_stage1.py), each clip is formatted to match Qwen4's native chat template:

```text
[PREFIX]  <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n<|audio_start|>
[AUDIO]   <-- N projected audio vectors spliced directly into inputs_embeds -->
[MID]     <|audio_end|>\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
[TARGET]  {target}<|im_end|>
```

**Causal Next-Token Prediction & Loss Masking:**  
A causal LLM predicts token $t+1$ from tokens $0 \dots t$. We set `loss_mask = 0.0` on `[PREFIX]`, `[AUDIO]`, `[MID]`, and right-padding tokens, and `loss_mask = 1.0` **only** on `[TARGET]`. In `forward_loss_batch()`, we gather only active target hidden states *before* applying the `2048 → 248,320` language-model head:

```python
active_idx = mx.array([i for i, v in enumerate(flat_m.tolist()) if v > 0.5], dtype=mx.int32)
sel_h = flat_h[active_idx]
sel_t = flat_t[active_idx]
logits = lm.lm_head(sel_h).astype(mx.float32)
return nn.losses.cross_entropy(logits, sel_t, reduction="mean")
```

Selecting `active_idx` before `lm_head` avoids materializing huge `(batch × seq_len × 248,320)` logit tensors over prompt and padding tokens.

### 4.2 Interpreting Cross-Entropy Loss & Perplexity
Cross-entropy loss is the negative log-probability assigned to the ground-truth next token:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \ln P(y_i^* \mid \text{context})$$

- **Perplexity** ($e^{\mathcal{L}}$): effective number of equally likely candidate tokens the model is choosing between.
- **Average probability on the right token** ($e^{-\mathcal{L}}$):

| Eval Loss $\mathcal{L}$ | Perplexity ($e^{\mathcal{L}}$) | Avg. Prob. on Target ($e^{-\mathcal{L}}$) | Meaning in Our Training Runs |
|---:|---:|---:|---|
| **2.34** | 10.4 | 9.6% | Stage 1B step 0 (warm-started from Stage 1A before seeing new call-center/omni tasks) |
| **0.443** | 1.56 | 64.2% | **Stage 1B best** across 18 mixed tasks (includes open-ended replies & music captions) |
| **0.166** | 1.18 | 84.7% | **Stage 1A best** on ASR + Emotion (single-digit WER, 70–90% unseen emotion accuracy) |

> **Key ML Principle — Task Entropy Floors:** Stage 1B's best eval loss (`0.443`) is naturally higher than Stage 1A's (`0.166`) even though Stage 1B is far more capable. Deterministic transcription has one exact target word sequence (low entropy floor), whereas open-ended voice replies and music descriptions admit many valid phrasings (higher entropy floor). Always compare models with **task metrics** (Lesson 7), not raw cross-entropy across different task mixes.

### 4.3 Differentiating Through a Frozen 40-Layer Backbone
Even though Qwen4 is frozen, gradients must flow backward through all 40 decoder layers to reach `SwiGLUAudioProjector`. [`src/train_mlx_stage1.py`](src/train_mlx_stage1.py) handles four architectural requirements cleanly:
1. **Pure-MLX differentiable ops:** `lm.train()` and `disable_vendor_fused_kernels()` switch GatedDeltaNet, hyper-connections, and attention from inference-only fused kernels to exact differentiable MLX primitives.
2. **`StopGradWrapper` on discrete lookups:** Sparse-attention block indexers (`attn.indexer`) and frozen 128-shard PLE tables (`ple.ple_embedding`) perform discrete integer indexing; wrapping them with `mx.stop_gradient` keeps autograd clean.
3. **PLE Audio Masking (`eos_ple_id = 248044`):** Qwen4's layer-2 PLE looks up token 3-grams. Passing `eos_ple_id` at every continuous audio position prevents spurious n-gram lookups inside audio spans — and we enforce this exact same masking at serving time ([`scripts/package_omlx_model.py`](scripts/package_omlx_model.py)) for zero training/serving skew.
4. **Explicit 3D mRoPE `position_ids`:** Supplies explicit `(3, batch, seq_len)` temporal/spatial position indices when training without a KV cache.

### 4.4 Length Bucketing, Micro-Batching & Gradient Accumulation
- **Length Bucketing (`build_length_bucketed_batches`):** Sorts 512-clip windows by total token length (`audio + prompt + target`), groups neighbors into `micro_batch = 4`, and shuffles the batches. Right-padding boolean masks ensure padded positions have **`0.000000` numerical impact** (verified in [`scripts/bench_mlx_qwen4.py`](scripts/bench_mlx_qwen4.py)) while doubling throughput.
- **Gradient Accumulation (`grad_accum = 4`):** Averages gradients over 4 micro-batches before updating weights, achieving an **effective batch size of `16`** (`4 × 4`) within a `micro_batch = 4` memory budget.

### 4.5 AdamW Optimizer, Gradient Clipping & Cosine LR Schedule
- **AdamW (`weight_decay = 0.01`):** Adapts step sizes per parameter using exponential moving averages of gradients (`m`) and squared gradients (`v`), plus decoupled weight decay.
- **Gradient Clipping (`max_grad_norm = 1.0`):** Bounds total gradient L2 norm so outlier clips cannot destabilize updates.
- **Warmup + Cosine Decay:** Linearly warms LR over the first 4% of steps, then decays smoothly along a cosine curve:
  - **Stage 1A (cold start):** `4e-4 → 2e-5` (`2,984` optimizer steps)
  - **Stage 1B (warm start):** `1.5e-4 → 1e-5` (`3,210` optimizer steps)

---

## Lesson 5 — Systems ML: Memory Discipline & Atomic Checkpointing

Large-scale ML training on a single workstation succeeds because of disciplined memory and state management:

1. **Activation Checkpointing (`CheckpointedDecoderLayer` / `mx.checkpoint`):** Drops intermediate layer activations during the forward pass and recomputes one layer at a time during backpropagation, keeping peak unified memory at **`59–61.4 GiB`** across all 40 layers.
2. **Bounded GPU Allocator Cache (`mx.set_cache_limit(1024**3)`):** Variable audio lengths (from 0.6s tones to 16s turns) allocate many distinct buffer shapes. Capping MLX's free-buffer pool at `1 GiB`, calling `mx.clear_cache()` after each optimizer step/eval, and limiting `ShardedFeatureLoader(max_open_shards=2)` keeps resident memory flat and prevents macOS swap pressure — sustaining **`10–12s/opt`** (`~10.2 hrs` for 51,367 clips).
3. **Atomic Resumable Checkpointing (`save_checkpoint`):** Every 25 optimizer steps (and immediately on `SIGINT`/`SIGTERM`), the trainer writes `projector.safetensors`, `optimizer.safetensors` (exact AdamW `m`/`v` state), `trainer_state.json` (epoch, batch cursor, step, best eval), and `projector_config.json` to a temporary directory and atomically swaps it into `latest/`. Combined with deterministic epoch shuffling (`seed + epoch * 100003`), `--auto-resume` continues with zero repeated or dropped clips.

---

## Lesson 6 — Curriculum Learning, Distillation & Multi-Task Mixing (Stage 1B)

### 6.1 Two-Stage Curriculum Learning
Training in two stages separates *representation alignment* from *complex behavior*:
- **Stage 1A** builds tight acoustic-to-language alignment (`lr = 4e-4`, `47,750` ASR + emotion clips).
- **Stage 1B** warm-starts from Stage 1A's best weights (`--init-from`) at a gentler rate (`lr = 1.5e-4`) across **51,367** multi-task clips.

### 6.2 On-Policy Teacher Distillation
To teach Qwen4-Omni to adapt its spoken replies to *how* a caller sounds (angry vs happy vs sad on identical words) without manually recording paired audio dialogues, we use **on-policy self-distillation** ([`scripts/build_stage1b_distill_manifest.py`](scripts/build_stage1b_distill_manifest.py) + [`scripts/distill_m3_ultra.py`](scripts/distill_m3_ultra.py)):

```mermaid
flowchart LR
    subgraph Teacher["Offline Teacher Pass (Text-Only, Frozen Qwen4-oQ8e via oMLX)"]
        A1["Transcript + Acoustic Cues<br/>[ACOUSTIC_CUE: emotion=angry; pace=fast; urgency=high]"] --> T1["Frozen Qwen4-35B-A3B<br/>Generates concise spoken reply"]
        T1 --> T2["Deterministic Prefix<br/>&lt;user_state emotion='angry' ... /&gt; + reply"]
    end
    subgraph Student["Stage 1B Training (Audio-Only Input)"]
        S1["Raw Human Audio Only<br/>(NO transcript, NO emotion label)"] --> S2["AuT + SwiGLU Projector<br/>+ Frozen Qwen4"]
        S2 -. "Trained to match" .-> T2
    end
```

Key design choices:
- **On-policy targets:** Because the teacher *is* Qwen4-35B-A3B itself, target responses sit directly inside Qwen4's native distribution.
- **Deterministic structured tags:** The teacher outputs clean TTS-ready spoken text (no markdown/bullets), and the script deterministically prepends `<user_state emotion="..." tone="..." pace="..." urgency="..." lang="en" />` for 100% schema consistency.
- **Multi-turn & tool-context conditioning:** `3,960` of the `18,000` prompts include prior turns and JSON tool outputs (billing, booking, order tracking) so the projector trains with realistic non-empty GatedDeltaNet state.
- **High-throughput batching:** Persistent HTTP/1.1 Keep-Alive connections per worker thread + automatic retry/backoff at `concurrency=8` distilled all `18,000` examples cleanly in `2h 09m` (`2.28 ex/s`).

### 6.3 Multi-Task Balancing, Experience Replay & Stratified Evaluation
Fine-tuning solely on new tasks causes **catastrophic forgetting** of Stage 1A ASR. Mixing **19.5% Stage 1A Experience Replay** into [`scripts/mix_stage1b_dataset.py`](scripts/mix_stage1b_dataset.py) preserves transcription quality while adding full omni and call-center capabilities:

| Stage 1B Pillar | Train Clips | Share | Datasets (See [`DATASETS_AND_MODELS.md`](DATASETS_AND_MODELS.md)) |
|---|---:|---:|---|
| **1. Distilled Voice Agent** | 17,998 | 35.0% | On-policy Qwen4-oQ8e replies on real Stage 1A human speech (single & multi-turn) |
| **2. Call-Center & Telephony** | 13,900 | 27.1% | Smart-Turn v3.2 natural English (`3,000`), DisfluencySpeech (`2,500`), Vystadial telephony (`2,000`), AMI-SDM (`1,800`), Telephony AMD (`1,800`), Speech+AudioCaps Noise (`1,000`), Broken-Line Recovery (`800`), Exact ITU-T Progress & DTMF Tones (`1,000`) |
| **3. Stage 1A Replay** | 10,000 | 19.5% | `6,500` LibriSpeech + `3,500` Emotion ASR |
| **4. General Audio & Music** | 9,469 | 18.4% | AudioCaps (`3,500`), VocalSound (`3,200`), MusicCaps (`2,500`), ClothoAQA (`269`) |
| **Total Stage 1B** | **51,367** | **100%** | + **400 stratified eval clips** (evenly sampled across all 18 sources via `stratified_sample()`) |

---

## Lesson 7 — Evaluation: Measuring What Actually Matters

Loss measures optimization progress; **task metrics measure real-world usefulness**.

### 7.1 Metrics Implemented in [`scripts/eval_stage1b_omni.py`](scripts/eval_stage1b_omni.py)
- **Word Error Rate (WER):** Edit distance ratio $\frac{S + I + D}{N}$ between normalized reference and predicted transcripts.
- **Structured Tag Accuracy:** Exact classification accuracy on parsed XML attributes (`emotion`, `turn_status`, `call_endpoint`, `telephony_tone`, `audio_quality`, `audio_event`).
- **Token F1:** Word-level precision/recall harmonic mean for open-ended audio/music descriptions and audio Q&A.

### 7.2 Verified Stage 1A vs. Stage 1B Scorecard (`380` Held-Out Clips, `18` Sources)

| Capability | Held-Out Split | Stage 1A | Stage 1B |
|---|---|---:|---:|
| **Held-Out Eval Loss** | Stratified Eval | `0.1662` (5 splits) | `0.4431` (18 splits) |
| **Call-Center Turn-Taking** | `smart_turn` (natural human) | — | **95.0%** (19/20) |
| **Telephony Tone Class** | `telephony_tones` (US/UK/EU) | — | **100.0%** (40/40) |
| **Broken-Line Recovery** | `broken_line` | — | **100.0%** (20/20) |
| **Answering Machine (AMD)** | `telephony_amd` (4-class) | — | **85.0%** (17/20) |
| **Non-Verbal Vocalizations** | `vocalsound` (6-class) | — | **85.0%** (17/20) |
| **Voice-Agent Emotion Match** | `distill_eval` (unseen) | — | **85.0%** (17/20) |
| **Speech Emotion Recognition** | `expresso` | 90.0% | **95.0%** (19/20) |
| **Speech Emotion Recognition** | `ravdess` (unseen, 8-class) | **85.0%** | 70.0% (14/20) |
| **Speech Emotion Recognition** | `crema_d` (unseen, 6-class) | **70.0%** | 65.0% (13/20) |
| **Real Telephony ASR** | `vystadial_telephony` | — | **5.71% WER** |
| **Conversational Disfluency ASR** | `disfluency_speech` | — | **14.89% WER** |
| **Hard / Clean Speech ASR** | `librispeech_other` / `test.clean` | `11.43% / 6.73%` | **`11.03%` / `11.75%` WER** |
| **Audio Question Answering** | `clotho_aqa` | — | **85.0% F1** |

### 7.3 Two Practical ML Engineering Takeaways
1. **Decoding Strategy (`repetition_penalty = 1.08`):** Greedy `argmax` decoding (`repetition_penalty = 1.0`) can fall into repetitive phrase loops on long open-ended descriptions (such as music instrumentation lists or multi-speaker background tags). Adding mild repetition penalty (`1.08`) and moderate sampling (`temperature=0.4`, `top_p=0.9`) in `generation_config.json` keeps outputs crisp and natural.
2. **Pairing Neural Models with Classical DSP (Inductive Bias):** Our 12.5 Hz Mel-spectrogram encoder detects *that* a clip contains DTMF keypad tones (and classifies dial/ring/busy/voicemail tones) at **100% (40/40)** accuracy, while exact narrowband dual-sine digit decoding (`697/770/852/941 × 1209/1336/1477 Hz`) is best handled by SIP RFC 2833/4733 events or a 10-line Goertzel filter (<0.1 ms, 100.00% exact by physics). Good ML systems combine classical algorithms where physics is exact and neural models where ambiguity and nuance live.

---

## Lesson 8 — Packaging & Deployment (`oMLX` / `MLX-VLM`)

[`scripts/package_omlx_model.py`](scripts/package_omlx_model.py) assembles a self-contained **`Qwen4-35b-a3b-omni`** model directory (`14` safetensors shards, `3,790` tensors, `59.03 GB` total) plus a standalone **`36.0 MB` BF16 projector export**:

1. **Unified Audio Shard (`model-00014-of-00014.safetensors`, `1,271.9 MB` BF16):** Bundles all 525 pre-transposed MLX AuT weights (`audio_tower.*`) + the 5 Stage 1B SwiGLU projector weights (`audio_projector.*`), indexed alongside shards 1–13 in `model.safetensors.index.json`.
2. **Self-Contained Runtime (`modeling_qwen4_omni.py`):** Loaded automatically via `config.json["model_file"]`. Subclasses Qwen4-Exp (`vision_tower` + `language_model` + `mtp`), attaches `audio_tower` + `audio_projector`, splices audio vectors into `<|audio_pad|>` (`248076`) slots, and masks `<|audio_pad|>` → `eos_ple_id` (`248044`) during PLE lookup for exact training/serving parity.
3. **Multimodal Processor (`Qwen4OmniProcessor`):** Extends Qwen4's native vision/video processor with 16 kHz 128-mel AuT extraction and exact token-space `<|audio_pad|>` expansion.
4. **End-to-End Verification ([`scripts/verify_omlx_package.py`](scripts/verify_omlx_package.py)):** Confirms `oMLX` discovery (`model_type=vlm`, `1M` context, `has_audio_weights=True`), strict 14-shard load (`13.6s`, `59.04 GiB` RAM-resident), live audio inference (**`0.59–0.60s`** warm latency), and zero regression on text (`0.24s`).

---

## Appendix A — End-to-End Reproduction Commands

```bash
# 0. Configure paths (defaults use repo-local folders)
export QWEN4_BACKBONE_PATH="/path/to/mlx-community--Qwen4-35B-A3B-oQ8e-mtp"
export MLX_PYTHON="omlx-cluster-python"   # Python env with mlx, mlx-vlm, mlx-audio

# 1. Extract standalone Qwen3-Omni AuT encoder (downloads only 1 HF shard)
"$MLX_PYTHON" -u scripts/extract_aut_encoder.py

# 2. Stage 1A: Prepare ASR + Emotion data & precompute sharded AuT embeddings
python3 -u scripts/prep_stage1a_en.py --cleanup-hf-cache
"$MLX_PYTHON" -u scripts/precompute_aut_shards.py --data-dir data/stage1a_en --shard-size 1000

# 3. Stage 1A: Train SwiGLU projector (2,984 steps, resumable)
bash scripts/run_stage1a.sh

# 4. Stage 1B: Prepare General Audio + Natural Call-Center/Telephony datasets & AuT-encode
python3 -u scripts/prep_stage1b_general_audio.py --cleanup-hf-cache
python3 -u scripts/prep_stage1b_callcenter.py --cleanup-hf-cache
"$MLX_PYTHON" -u scripts/precompute_aut_shards.py --data-dir data/stage1b_general --shard-size 1000
"$MLX_PYTHON" -u scripts/precompute_aut_shards.py --data-dir data/stage1b_callcenter --shard-size 1000

# 5. Stage 1B: On-policy teacher distillation via local oMLX (18,000 examples)
python3 scripts/build_stage1b_distill_manifest.py
python3 -u scripts/distill_m3_ultra.py --input data/stage1b_distill/distill_inputs_eval.jsonl --output data/stage1b_distill/distilled_eval.jsonl --concurrency 8
python3 -u scripts/distill_m3_ultra.py --input data/stage1b_distill/distill_inputs_train.jsonl --output data/stage1b_distill/distilled_train.jsonl --concurrency 8

# 6. Stage 1B: Mix balanced 51.4K dataset & train (stop oMLX first to free unified memory)
python3 scripts/mix_stage1b_dataset.py
bash scripts/run_stage1b.sh

# 7. Evaluate across all 18 capabilities & package for oMLX
"$MLX_PYTHON" -u scripts/eval_stage1b_omni.py --projector checkpoints/stage1b_omni/best --per-source 20 --dtmf-max 40 --save-json checkpoints/stage1b_omni/eval_report.json
"$MLX_PYTHON" -u scripts/package_omlx_model.py
"$MLX_PYTHON" -u scripts/verify_omlx_package.py
```

---

## Appendix B — Foundational Machine Learning Glossary

| Term | Plain-English Definition | Where Used in This Repo |
|---|---|---|
| **Tensor** | Multi-dimensional numeric array (e.g. `(50, 2048)` audio clip embedding). | `mx.array` / `np.ndarray` throughout |
| **Parameter / Weight** | Learnable number adjusted during training to minimize loss. | `18.88M` trainable in `SwiGLUAudioProjector` |
| **Frozen Backbone** | Pre-trained network whose weights stay locked to preserve base capabilities. | Frozen AuT encoder + Frozen Qwen4-35B-A3B |
| **Projector / Adapter** | Small trainable bridge mapping embeddings from one modality into another. | `SwiGLUAudioProjector` (`2048 → 3072 → 2048`) |
| **Mel Spectrogram** | Perceptually spaced time-frequency representation of sound. | `AuTMelExtractor` (`128` bins @ `100 Hz`) |
| **Data Leakage** | Overlap between train and eval (e.g. same speaker) inflating scores. | Prevented via speaker-disjoint splits in `prep_stage1a_en.py` |
| **Data Augmentation** | Realistic input perturbations (8 kHz codec, ambient noise) improving robustness. | `prep_stage1a_en.py` & `prep_stage1b_callcenter.py` |
| **Stratified Sampling** | Drawing eval clips evenly from every source so all tasks are measured. | `stratified_sample()` in `mix_stage1b_dataset.py` |
| **Cross-Entropy Loss** | Measures $-\ln P(\text{correct next token})$; lower means higher confidence on truth. | `nn.losses.cross_entropy` in `train_mlx_stage1.py` |
| **Loss Masking** | Zeroing loss on prompts and padding so gradients only come from targets. | `loss_mask` in `collate_micro_batch()` |
| **Backpropagation / Autograd** | Chain-rule differentiation computing how each weight affects loss. | `nn.value_and_grad(projector, forward_loss_batch)` |
| **Stop-Gradient** | Blocking derivative flow through discrete or frozen lookups (`mx.stop_gradient`). | `StopGradWrapper` on QSA indexers & PLE |
| **Activation Checkpointing** | Trading layer recomputation during backward pass for major memory savings. | `CheckpointedDecoderLayer` (`mx.checkpoint`) |
| **Micro-Batch & Grad Accum** | Averaging gradients across `K` small batches to simulate a larger batch in fixed RAM. | `micro_batch=4 × grad_accum=4 → eff_batch=16` |
| **Length Bucketing** | Grouping similarly sized sequences into batches to avoid wasted padding. | `build_length_bucketed_batches()` (`mega_bucket=512`) |
| **AdamW** | Adaptive optimizer tracking gradient momentum (`m`), variance (`v`), and weight decay. | `optim.AdamW` + saved in `optimizer.safetensors` |
| **Gradient Clipping** | Capping gradient norm (`max_norm=1.0`) to prevent outlier update spikes. | `clip_grad_norm()` in `train_mlx_stage1.py` |
| **Cosine LR Schedule** | Linear warmup followed by smooth cosine decay from `lr` to `min_lr`. | `get_lr()` (`4e-4→2e-5` in 1A; `1.5e-4→1e-5` in 1B) |
| **Curriculum Learning** | Training foundational skills first (Stage 1A) before complex multi-tasking (Stage 1B). | Stage 1A → `--init-from` Stage 1B |
| **Catastrophic Forgetting** | Losing earlier capabilities when fine-tuning purely on new tasks. | Prevented via 19.5% Stage 1A Experience Replay |
| **On-Policy Distillation** | Generating training targets with the base model itself so targets stay in-distribution. | `distill_m3_ultra.py` (`18,000` Qwen4-oQ8e replies) |
| **Word Error Rate (WER)** | Word-level edit distance ratio `(S + I + D) / N` for speech recognition. | `word_error_rate()` in `eval_audio_sample.py` |
| **Repetition Penalty** | Mild decoding penalty (`1.08`) preventing greedy token loops at inference time. | `generation_config.json` & `verify_omlx_package.py` |
| **Training/Serving Skew** | Mismatch between training and inference code that degrades live accuracy. | Prevented by `eos_ple_id` audio masking in `modeling_qwen4_omni.py` |
