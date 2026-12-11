#!/usr/bin/env python3
"""
Download & prepare Stage 1B Call-Center & Natural Conversational Audio (~13.9K train + 640 eval)
into `data/stage1b_callcenter`.

Strongly prefers natural human Hugging Face datasets over synthesis:
  1. Turn-Taking & Conversational Disfluencies:
       - pipecat-ai/smart-turn-data-v3.2-train & test (filtered strictly to
         `language == "eng"` AND `synthetic == False` natural human speech)
       - amaai-lab/DisfluencySpeech (real English fillers/hesitations/false starts/<laughter>)
  2. Real Telephony, Far-Field Noise, Scene Mixing & AMD:
       - BrunoHays/vystadial-telephony-en (real phone-call booking dialogues + speaking pace)
       - edinburghcstr/ami `sdm` (real far-field noisy/echoey multi-speaker room speech + pace)
       - AbijahKaj/telephony-amd-dataset (real telephony `human` / `voicemail` / `ivr` / `answering_machine`)
       - Real noisy-environment speech: real natural speech mixed with real AudioCaps scenes
         (traffic, sirens, crowds, rain) at 2-10 dB SNR + explicit speaking pace & scene tags
       - Severe packet-drop / broken-line unintelligible recovery (800 train + 40 eval clips)
  3. Full Telephony & DTMF Tone Recognition (Exact ITU-T Signal Physics):
       - US/UK/EU dial_tone, ringback, busy_signal, voicemail_beep (standalone & after real speech),
         and ITU-T Q.23 DTMF keypad presses (`0-9`, `*`, `#`, single & multi-digit sequences with phone noise).

Usage:
    python3 -u scripts/prep_stage1b_callcenter.py --cleanup-hf-cache
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import shutil
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf_cache_cc"))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly


TARGET_SR = 16000
MAX_DURATION_S = 18.0
MIN_DURATION_S = 0.45

# ITU-T Q.23 DTMF frequencies (Hz)
DTMF_FREQS = {
    "1": (697, 1209), "2": (697, 1336), "3": (697, 1477),
    "4": (770, 1209), "5": (770, 1336), "6": (770, 1477),
    "7": (852, 1209), "8": (852, 1336), "9": (852, 1477),
    "*": (941, 1209), "0": (941, 1336), "#": (941, 1477),
}
DTMF_KEYS = list(DTMF_FREQS.keys())
AMD_LABELS = ["human", "voicemail", "ivr", "answering_machine"]


def decode_audio_16k(audio_cell: dict, min_dur: float = MIN_DURATION_S) -> np.ndarray | None:
    raw_bytes = audio_cell.get("bytes")
    if not raw_bytes:
        return None
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    dur = len(wav) / TARGET_SR
    if dur < min_dur or dur > MAX_DURATION_S:
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return wav


def list_parquet_shards(dataset_id: str, config: str, split: str) -> list[str]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    data = json.loads(urllib.request.urlopen(url).read())
    return sorted(
        f"{f['config']}/{f['split']}/{f['filename']}"
        for f in data["parquet_files"]
        if f["config"] == config and f["split"] == split
    )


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


def compute_pace(text: str, dur_s: float) -> str:
    words = len(re.findall(r"[A-Za-z0-9']+", text))
    wps = words / max(0.3, dur_s)
    if wps >= 3.3:
        return "fast"
    if wps <= 1.9:
        return "slow"
    return "normal"


def clean_sentence(text: str) -> str:
    t = " ".join(text.strip().split())
    if not t:
        return t
    if t.isupper():
        t = t.lower()
        t = t[0].upper() + t[1:]
    return t


def add_phone_noise(wav: np.ndarray, rng: random.Random, snr_db: float | None = None) -> np.ndarray:
    """8 kHz telephony bandlimit + realistic line noise."""
    down = resample_poly(wav, 1, 2)
    up = resample_poly(down, 2, 1)[: len(wav)].astype(np.float32)
    if snr_db is None:
        snr_db = rng.uniform(14.0, 28.0)
    sig_pow = float(np.mean(up**2)) + 1e-9
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
        0.0, math.sqrt(noise_pow), size=len(up)
    ).astype(np.float32)
    return np.clip(up + noise, -0.98, 0.98)


def make_packet_drop_unintelligible(wav: np.ndarray, rng: random.Random) -> np.ndarray:
    """Heavily degrade real speech with severe cellular dropouts + loud static so it is genuinely unintelligible."""
    out = wav.copy()
    n = len(out)
    pos = 0
    while pos < n:
        chunk = rng.randint(640, 1920)
        if rng.random() < rng.uniform(0.55, 0.78):
            out[pos : min(n, pos + chunk)] *= rng.uniform(0.0, 0.05)
        pos += chunk
    return add_phone_noise(out, rng, snr_db=rng.uniform(-4.0, 2.0))


def synth_tone_seg(freqs: tuple[float, ...], dur_s: float, amp: float = 0.28) -> np.ndarray:
    n = int(round(dur_s * TARGET_SR))
    t = np.arange(n, dtype=np.float32) / TARGET_SR
    sig = np.zeros(n, dtype=np.float32)
    for f in freqs:
        sig += np.sin(2.0 * np.pi * f * t)
    sig = (sig / max(1, len(freqs))) * amp
    fade = min(int(0.005 * TARGET_SR), n // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    return sig


def build_telephony_tone_clips(
    audio_dir: Path,
    speech_pool: list[dict],
    rng: random.Random,
    n_train: int = 1000,
    n_eval: int = 100,
) -> tuple[list[dict], list[dict]]:
    """Generate exact ITU-T US/UK/EU telephony progress tones + DTMF keypad clips."""
    tr_recs, ev_recs = [], []
    total = n_train + n_eval

    tone_prompts = [
        "Listen to the telephony audio and identify any dial tones, call-progress signals, or keypad DTMF tones.",
        "Identify the telephone signal or keypad tones in this audio clip and indicate the appropriate voice-agent action.",
    ]

    for idx in range(total):
        is_eval = idx >= n_train
        bucket = rng.random()
        region = rng.choice(["US", "UK", "EU"])
        amp = rng.uniform(0.18, 0.40)

        if bucket < 0.16:
            freqs = (425.0,) if region == "EU" else (350.0, 440.0)
            dur_s = rng.uniform(1.5, 3.5)
            wav = synth_tone_seg(freqs, dur_s, amp)
            tone_type = "dial_tone"
            target = f'<telephony_tone type="dial_tone" region="{region}" />\n<wait /> Continuous dial tone detected; no caller speech yet.'
        elif bucket < 0.34:
            if region == "US":
                freqs, on_s, off_s = (440.0, 480.0), 2.0, rng.uniform(1.0, 2.5)
                wav = np.concatenate([synth_tone_seg(freqs, on_s, amp), np.zeros(int(off_s * TARGET_SR), dtype=np.float32)])
            elif region == "UK":
                freqs = (400.0, 450.0)
                wav = np.concatenate([
                    synth_tone_seg(freqs, 0.4, amp),
                    np.zeros(int(0.2 * TARGET_SR), dtype=np.float32),
                    synth_tone_seg(freqs, 0.4, amp),
                    np.zeros(int(rng.uniform(1.2, 2.0) * TARGET_SR), dtype=np.float32),
                ])
            else:
                freqs = (425.0,)
                wav = np.concatenate([
                    synth_tone_seg(freqs, 1.0, amp),
                    np.zeros(int(rng.uniform(1.5, 2.5) * TARGET_SR), dtype=np.float32),
                ])
            tone_type = "ringback"
            target = f'<telephony_tone type="ringback" region="{region}" />\n<wait /> Outbound call is still ringing; waiting for the callee to answer.'
        elif bucket < 0.50:
            if region == "US":
                freqs, on_s, off_s = (480.0, 620.0), 0.5, 0.5
            elif region == "UK":
                freqs, on_s, off_s = (400.0,), 0.375, 0.375
            else:
                freqs, on_s, off_s = (425.0,), 0.5, 0.5
            reps = rng.randint(3, 5)
            parts = []
            for _ in range(reps):
                parts.append(synth_tone_seg(freqs, on_s, amp))
                parts.append(np.zeros(int(off_s * TARGET_SR), dtype=np.float32))
            wav = np.concatenate(parts)
            tone_type = "busy_signal"
            target = f'<telephony_tone type="busy_signal" region="{region}" />\n<hangup reason="busy" /> Line busy tone detected.'
        elif bucket < 0.68:
            beep_hz = rng.choice([800.0, 900.0, 1000.0, 1100.0])
            beep = synth_tone_seg((beep_hz,), rng.uniform(0.35, 0.85), amp)
            if speech_pool and rng.random() < 0.65:
                sp = rng.choice(speech_pool)
                swav, _ = sf.read(sp["audio_path"], dtype="float32")
                swav = swav[: int(6.0 * TARGET_SR)]
                gap = np.zeros(int(rng.uniform(0.15, 0.5) * TARGET_SR), dtype=np.float32)
                tail = np.zeros(int(rng.uniform(0.2, 0.5) * TARGET_SR), dtype=np.float32)
                wav = np.concatenate([swav, gap, beep, tail])
                target = (
                    '<telephony_tone type="voicemail_beep" />\n'
                    f'Voicemail greeting followed by a recording beep detected (prompt heard: "{sp["transcript"]}"). Ready to leave a voicemail message.'
                )
            else:
                lead = np.zeros(int(rng.uniform(0.2, 0.6) * TARGET_SR), dtype=np.float32)
                tail = np.zeros(int(rng.uniform(0.2, 0.6) * TARGET_SR), dtype=np.float32)
                wav = np.concatenate([lead, beep, tail])
                target = '<telephony_tone type="voicemail_beep" />\nVoicemail recording beep detected; ready to leave a message.'
            tone_type = "voicemail_beep"
        else:
            seq_len = rng.choices([1, 2, 3, 4, 5, 6], weights=[30, 15, 15, 20, 10, 10])[0]
            digits = [rng.choice(DTMF_KEYS) for _ in range(seq_len)]
            parts = [np.zeros(int(rng.uniform(0.15, 0.35) * TARGET_SR), dtype=np.float32)]
            for d in digits:
                parts.append(synth_tone_seg(DTMF_FREQS[d], rng.uniform(0.12, 0.26), amp))
                parts.append(np.zeros(int(rng.uniform(0.10, 0.28) * TARGET_SR), dtype=np.float32))
            wav = np.concatenate(parts)
            seq_str = "".join(digits)
            tone_type = "dtmf"
            target = f'<telephony_tone type="dtmf" keys="{seq_str}" />\nCaller entered keypad DTMF sequence: {seq_str}.'

        wav = add_phone_noise(wav, rng, snr_db=rng.uniform(12.0, 30.0))
        split_tag = "eval" if is_eval else "train"
        rec_id = f"tone_{split_tag}_{tone_type}_{idx:04d}"
        out_flac = audio_dir / "telephony_tones" / split_tag / f"{rec_id}.flac"
        dur = save_flac(wav, out_flac)
        rec = {
            "id": rec_id,
            "source": "telephony_tones",
            "task": "telephony_tone",
            "tone_type": tone_type,
            "audio_path": str(out_flac),
            "duration_s": dur,
            "prompt": rng.choice(tone_prompts),
            "target": target,
        }
        (ev_recs if is_eval else tr_recs).append(rec)

    return tr_recs, ev_recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=REPO_ROOT / "data" / "stage1b_callcenter", type=Path)
    parser.add_argument("--cleanup-hf-cache", action="store_true")
    args = parser.parse_args()

    rng = random.Random(303)
    out_dir: Path = args.out_dir
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    train_records: list[dict] = []
    eval_records: list[dict] = []

    # ------------------------------------------------------------------
    # 1. Pipecat Smart-Turn v3.2 (natural English human speech only: synthetic == False)
    # ------------------------------------------------------------------
    print("\n[1/7] Processing Pipecat Smart-Turn v3.2 (natural human English turn-taking)...")
    turn_prompt = (
        "Listen to the caller's audio and determine whether they have finished their turn "
        "(complete) or paused mid-thought (incomplete)."
    )

    for ds_name, max_shards, target_list, limit in [
        ("pipecat-ai/smart-turn-data-v3.2-train", 14, train_records, 3000),
        ("pipecat-ai/smart-turn-data-v3.2-test", 4, eval_records, 120),
    ]:
        shards = list_parquet_shards(ds_name, "default", "train")[:max_shards]
        cnt_comp, cnt_inc = 0, 0
        half = limit // 2
        for s_idx, rel in enumerate(shards):
            if cnt_comp >= half and cnt_inc >= half:
                break
            pq_path = download_shard(ds_name, rel)
            tbl = pq.read_table(pq_path, columns=["audio", "id", "language", "endpoint_bool", "synthetic"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            for i in idxs:
                if cnt_comp >= half and cnt_inc >= half:
                    break
                if (tbl["language"][i].as_py() or "").lower() != "eng":
                    continue
                if bool(tbl["synthetic"][i].as_py()):
                    continue
                is_complete = bool(tbl["endpoint_bool"][i].as_py())
                if is_complete and cnt_comp >= half:
                    continue
                if (not is_complete) and cnt_inc >= half:
                    continue
                wav = decode_audio_16k(tbl["audio"][i].as_py())
                if wav is None:
                    continue
                split_tag = "tr" if target_list is train_records else "ev"
                raw_id = str(tbl["id"][i].as_py())[:12]
                rec_id = f"st_{split_tag}_{s_idx:02d}_{raw_id}"
                out_flac = audio_dir / "smart_turn" / split_tag / f"{rec_id}.flac"
                dur = save_flac(wav, out_flac)
                if is_complete:
                    cnt_comp += 1
                    tgt = '<turn_status status="complete" />\nThe caller has finished speaking; ready to respond.'
                else:
                    cnt_inc += 1
                    tgt = '<turn_status status="incomplete" />\n<wait /> The caller paused mid-thought and is not finished speaking yet.'
                target_list.append(
                    {
                        "id": rec_id,
                        "source": "smart_turn",
                        "task": "turn_taking",
                        "turn_status": "complete" if is_complete else "incomplete",
                        "audio_path": str(out_flac),
                        "duration_s": dur,
                        "prompt": turn_prompt,
                        "target": tgt,
                    }
                )
        print(f"      {ds_name}: complete={cnt_comp}, incomplete={cnt_inc}")

    # ------------------------------------------------------------------
    # 2. DisfluencySpeech (real conversational fillers, hesitations, false starts, <laughter>)
    # ------------------------------------------------------------------
    print("\n[2/7] Processing DisfluencySpeech (amaai-lab/DisfluencySpeech)...")
    disf_prompt = (
        "Listen to this natural conversational speech, note speaking pace and any hesitations "
        "or disfluencies, and provide the clean intended transcript."
    )
    for split, target_list, limit in [("train", train_records, 2500), ("test", eval_records, 100)]:
        shards = list_parquet_shards("amaai-lab/DisfluencySpeech", "default", split)
        cnt = 0
        for s_idx, rel in enumerate(shards):
            if cnt >= limit:
                break
            pq_path = download_shard("amaai-lab/DisfluencySpeech", rel)
            tbl = pq.read_table(pq_path, columns=["audio", "transcript_annotated", "transcript_c"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            for i in idxs:
                if cnt >= limit:
                    break
                clean_txt = clean_sentence(tbl["transcript_c"][i].as_py() or "")
                ann_txt = (tbl["transcript_annotated"][i].as_py() or "").strip()
                if not clean_txt:
                    continue
                wav = decode_audio_16k(tbl["audio"][i].as_py())
                if wav is None:
                    continue
                rec_id = f"disf_{split[:2]}_{s_idx:02d}_{i:05d}"
                out_flac = audio_dir / "disfluency" / split / f"{rec_id}.flac"
                dur = save_flac(wav, out_flac)
                pace = compute_pace(clean_txt, dur)
                has_laugh = "<laughter>" in ann_txt.lower()
                has_disf = "{" in ann_txt
                tag = f'<user_state pace="{pace}" disfluent="{str(has_disf).lower()}" laughter="{str(has_laugh).lower()}" lang="en" />'
                target_list.append(
                    {
                        "id": rec_id,
                        "source": "disfluency_speech",
                        "task": "disfluency_asr",
                        "audio_path": str(out_flac),
                        "duration_s": dur,
                        "transcript": clean_txt,
                        "pace": pace,
                        "prompt": disf_prompt,
                        "target": f"{tag}\n{clean_txt}",
                    }
                )
                cnt += 1
        print(f"      DisfluencySpeech {split}: {cnt} clips")

    # ------------------------------------------------------------------
    # 3. Vystadial Telephony EN (real human phone-call booking dialogues)
    # ------------------------------------------------------------------
    print("\n[3/7] Processing Vystadial Telephony EN (BrunoHays/vystadial-telephony-en)...")
    tele_prompt = "Transcribe this telephone call utterance accurately and note the caller's speaking pace."
    vyst_shards = list_parquet_shards("BrunoHays/vystadial-telephony-en", "default", "test")
    vyst_all = []
    for s_idx, rel in enumerate(vyst_shards):
        pq_path = download_shard("BrunoHays/vystadial-telephony-en", rel)
        tbl = pq.read_table(pq_path, columns=["audio", "audio_id", "transcription"])
        for i in range(tbl.num_rows):
            txt = clean_sentence(tbl["transcription"][i].as_py() or "")
            if not txt or len(txt.split()) < 2:
                continue
            wav = decode_audio_16k(tbl["audio"][i].as_py())
            if wav is None:
                continue
            aid = re.sub(r"[^A-Za-z0-9_-]", "", str(tbl["audio_id"][i].as_py()))[-20:]
            rec_id = f"vyst_{s_idx}_{i:05d}_{aid}"
            out_flac = audio_dir / "vystadial" / f"s{s_idx:02d}" / f"{rec_id}.flac"
            dur = save_flac(wav, out_flac)
            pace = compute_pace(txt, dur)
            vyst_all.append(
                {
                    "id": rec_id,
                    "source": "vystadial_telephony",
                    "task": "telephony_asr",
                    "audio_path": str(out_flac),
                    "duration_s": dur,
                    "transcript": txt,
                    "pace": pace,
                    "prompt": tele_prompt,
                    "target": f'<user_state pace="{pace}" audio_quality="telephony" lang="en" />\n{txt}',
                }
            )
    rng.shuffle(vyst_all)
    eval_records.extend(vyst_all[:80])
    train_records.extend(vyst_all[80:2080])
    print(f"      Vystadial Telephony: {len(vyst_all[80:2080])} train, {len(vyst_all[:80])} eval")

    # ------------------------------------------------------------------
    # 4. AMI SDM (Single Distant Microphone — real noisy/reverberant far-field speech)
    # ------------------------------------------------------------------
    print("\n[4/7] Processing AMI SDM far-field noisy speech (edinburghcstr/ami)...")
    ami_prompt = "Transcribe this noisy far-field room recording accurately and note the speaking pace."
    for split, max_shards, target_list, limit in [
        ("train", 5, train_records, 1800),
        ("test", 1, eval_records, 80),
    ]:
        shards = list_parquet_shards("edinburghcstr/ami", "sdm", split)[:max_shards]
        cnt = 0
        for s_idx, rel in enumerate(shards):
            if cnt >= limit:
                break
            pq_path = download_shard("edinburghcstr/ami", rel)
            tbl = pq.read_table(pq_path, columns=["audio", "audio_id", "text"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            for i in idxs:
                if cnt >= limit:
                    break
                txt = clean_sentence(tbl["text"][i].as_py() or "")
                if not txt or len(txt.split()) < 3:
                    continue
                wav = decode_audio_16k(tbl["audio"][i].as_py())
                if wav is None:
                    continue
                rec_id = f"ami_{split[:2]}_{s_idx:02d}_{i:05d}"
                out_flac = audio_dir / "ami_sdm" / split / f"{rec_id}.flac"
                dur = save_flac(wav, out_flac)
                pace = compute_pace(txt, dur)
                target_list.append(
                    {
                        "id": rec_id,
                        "source": "ami_sdm",
                        "task": "noisy_asr",
                        "audio_path": str(out_flac),
                        "duration_s": dur,
                        "transcript": txt,
                        "pace": pace,
                        "prompt": ami_prompt,
                        "target": f'<user_state pace="{pace}" audio_quality="far_field_noisy" lang="en" />\n{txt}',
                    }
                )
                cnt += 1
        print(f"      AMI SDM {split}: {cnt} clips")

    # ------------------------------------------------------------------
    # 5. Telephony AMD Dataset (real human vs voicemail vs IVR vs answering machine)
    # ------------------------------------------------------------------
    print("\n[5/7] Processing Telephony AMD (AbijahKaj/telephony-amd-dataset)...")
    amd_prompt = (
        "Listen to the start of this phone call and classify whether it is a live human, "
        "voicemail, IVR menu, or answering machine."
    )
    amd_actions = {
        "human": "Live human answered the call; begin the conversation naturally.",
        "voicemail": "Voicemail system detected; wait for the beep before leaving a message.",
        "ivr": "Automated IVR menu detected; listen for menu options or navigate via DTMF.",
        "answering_machine": "Answering machine greeting detected; wait for the tone to leave a message.",
    }
    for split, target_list, limit in [("train", train_records, 1800), ("test", eval_records, 80)]:
        shards = list_parquet_shards("AbijahKaj/telephony-amd-dataset", "default", split)
        cnt = 0
        for s_idx, rel in enumerate(shards):
            if cnt >= limit:
                break
            pq_path = download_shard("AbijahKaj/telephony-amd-dataset", rel)
            tbl = pq.read_table(pq_path, columns=["audio", "label"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            for i in idxs:
                if cnt >= limit:
                    break
                wav = decode_audio_16k(tbl["audio"][i].as_py())
                if wav is None:
                    continue
                lbl = AMD_LABELS[int(tbl["label"][i].as_py())]
                rec_id = f"amd_{split[:2]}_{lbl}_{s_idx:02d}_{i:05d}"
                out_flac = audio_dir / "telephony_amd" / split / f"{rec_id}.flac"
                dur = save_flac(wav, out_flac)
                target_list.append(
                    {
                        "id": rec_id,
                        "source": "telephony_amd",
                        "task": "call_amd",
                        "label": lbl,
                        "audio_path": str(out_flac),
                        "duration_s": dur,
                        "prompt": amd_prompt,
                        "target": f'<call_endpoint type="{lbl}" />\n{amd_actions[lbl]}',
                    }
                )
                cnt += 1
        print(f"      Telephony AMD {split}: {cnt} clips")

    # ------------------------------------------------------------------
    # 6. Noisy Real-World Scene Speech + Broken-Line Unintelligible Recovery
    #    (uses real speech from Stage 1A + real AudioCaps background scenes)
    # ------------------------------------------------------------------
    print("\n[6/7] Building real speech + AudioCaps background noise & broken-line recovery clips...")
    s1a_path = REPO_ROOT / "data" / "stage1a_en" / "train.jsonl"
    s1b_gen_path = REPO_ROOT / "data" / "stage1b_general" / "train.jsonl"
    speech_pool = [
        json.loads(l) for l in s1a_path.read_text().splitlines()
        if l.strip() and ('"source": "expresso"' in l or '"source": "librispeech"' in l)
    ]
    ac_pool = [
        json.loads(l) for l in s1b_gen_path.read_text().splitlines()
        if l.strip() and '"source": "audiocaps"' in l
    ]
    rng.shuffle(speech_pool)
    rng.shuffle(ac_pool)

    # 6A. Speech + Real Background Scene (1,000 train + 40 eval)
    bg_prompt = "Listen to the audio, describe any background noise or environment, note speaking pace, and transcribe what the speaker said."
    for idx in range(1040):
        sp = speech_pool[idx]
        bg = ac_pool[idx % len(ac_pool)]
        swav, _ = sf.read(sp["audio_path"], dtype="float32")
        bwav, _ = sf.read(bg["audio_path"], dtype="float32")
        if len(bwav) < len(swav):
            reps = (len(swav) // len(bwav)) + 1
            bwav = np.tile(bwav, reps)[: len(swav)]
        else:
            bwav = bwav[: len(swav)]
        snr_db = rng.uniform(2.0, 10.0)
        spow = float(np.mean(swav**2)) + 1e-9
        bpow = float(np.mean(bwav**2)) + 1e-9
        scale = math.sqrt(spow / (bpow * (10.0 ** (snr_db / 10.0))))
        mixed = np.clip(swav + bwav * scale, -0.98, 0.98).astype(np.float32)
        is_ev = idx >= 1000
        split_tag = "eval" if is_ev else "train"
        rec_id = f"bgmix_{split_tag}_{idx:04d}"
        out_flac = audio_dir / "noisy_scene_speech" / split_tag / f"{rec_id}.flac"
        dur = save_flac(mixed, out_flac)
        pace = compute_pace(sp["transcript"], dur)
        bg_cap = bg["caption"].rstrip(".")
        rec = {
            "id": rec_id,
            "source": "noisy_scene_speech",
            "task": "noisy_scene_asr",
            "audio_path": str(out_flac),
            "duration_s": dur,
            "transcript": sp["transcript"],
            "pace": pace,
            "prompt": bg_prompt,
            "target": (
                f'<user_state pace="{pace}" audio_quality="noisy" background="{bg_cap}" lang="en" />\n'
                f'{sp["transcript"]}'
            ),
        }
        (eval_records if is_ev else train_records).append(rec)

    # 6B. Severely broken/packet-dropped unintelligible audio (800 train + 40 eval)
    unint_replies = [
        "Sorry, the line broke up right there and I couldn't catch what you said—could you repeat that?",
        "I'm getting heavy static and audio dropouts on my end. Could you please say that one more time?",
        "Sorry, your audio cut out completely there. Could you repeat what you just said?",
    ]
    for idx in range(840):
        sp = speech_pool[1100 + idx]
        swav, _ = sf.read(sp["audio_path"], dtype="float32")
        bad = make_packet_drop_unintelligible(swav, rng)
        is_ev = idx >= 800
        split_tag = "eval" if is_ev else "train"
        rec_id = f"broken_{split_tag}_{idx:04d}"
        out_flac = audio_dir / "broken_line" / split_tag / f"{rec_id}.flac"
        dur = save_flac(bad, out_flac)
        rec = {
            "id": rec_id,
            "source": "broken_line",
            "task": "unintelligible_recovery",
            "audio_path": str(out_flac),
            "duration_s": dur,
            "prompt": "Respond naturally as a helpful phone agent based on the caller's audio.",
            "target": f'<audio_quality status="unintelligible" reason="packet_drop_static" />\n{rng.choice(unint_replies)}',
        }
        (eval_records if is_ev else train_records).append(rec)
    print("      Noisy scene speech: 1000 train, 40 eval | Broken-line recovery: 800 train, 40 eval")

    # ------------------------------------------------------------------
    # 7. Exact ITU-T US/UK/EU Telephony Progress & DTMF Keypad Tones
    # ------------------------------------------------------------------
    print("\n[7/7] Generating exact ITU-T telephony progress tones & DTMF sequences (1,000 train + 100 eval)...")
    t_tr, t_ev = build_telephony_tone_clips(audio_dir, speech_pool[2000:2500], rng, n_train=1000, n_eval=100)
    train_records.extend(t_tr)
    eval_records.extend(t_ev)
    print(f"      Telephony/DTMF tones: {len(t_tr)} train, {len(t_ev)} eval")

    rng.shuffle(train_records)
    tr_jsonl = out_dir / "train.jsonl"
    ev_jsonl = out_dir / "eval.jsonl"
    with tr_jsonl.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with ev_jsonl.open("w", encoding="utf-8") as f:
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
    print("\n=== Stage 1B Call-Center Dataset Ready ===")
    print(f"Train: {len(train_records)} clips ({tot_hrs:.1f} hours) -> {tr_jsonl}")
    print(f"Eval:  {len(eval_records)} clips -> {ev_jsonl}")
    print(f"Train breakdown: {by_src}")


if __name__ == "__main__":
    main()
