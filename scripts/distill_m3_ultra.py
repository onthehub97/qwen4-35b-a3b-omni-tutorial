#!/usr/bin/env python3
"""
Emotion-Conditioned Teacher Distillation Pipeline for Apple Silicon (oMLX).

Connects to a local oMLX server (default: http://127.0.0.1:8000/v1,
model: mlx-community--Qwen4-35B-A3B-oQ8e-mtp) to generate English
emotion-aware voice-agent responses from annotated transcripts using persistent
HTTP Keep-Alive connections and exponential backoff retries.

During Stage 1B training, the audio student sees ONLY the raw audio (no text
emotion hint) and is trained to reproduce the teacher's emotion-aware
<user_state ... /> tag + reply / tool call.

Usage:
  1. Quick live test against your running oMLX server (no files needed):
       python3 scripts/distill_m3_ultra.py --smoke-test

  2. Full resumable batch distillation from a JSONL manifest:
       python3 scripts/distill_m3_ultra.py \
         --input data/stage1b_distill/distill_inputs_train.jsonl \
         --output data/stage1b_distill/distilled_train.jsonl \
         --concurrency 8
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import queue
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = """You are a helpful, concise, emotionally intelligent English voice agent.
You will receive a user's spoken utterance together with an internal [ACOUSTIC_CUE] tag describing how the user actually sounded.

Rules:
1. Respond ONLY with your spoken reply (natural, concise, 1-3 sentences, suitable for TTS—no XML tags, no markdown bullets, no emojis).
2. Adapt your phrasing and action meaningfully to the vocal emotion:
   - If frustrated/angry/urgent: acknowledge empathetically in one short phrase, de-escalate, and move straight to resolution or escalation.
   - If hesitant/confused/uncertain: slow down, reassure, and ask one clear clarifying question.
   - If calm/neutral: be crisp, warm, and efficient.
3. Never mention the "[ACOUSTIC_CUE]" tag explicitly—act as if you naturally heard their voice.
"""

SMOKE_TEST_PAIRS = [
    {
        "id": "smoke_cancel_calm",
        "audio_path": "synthetic/cancel_calm.wav",
        "transcript": "Just cancel my subscription, please.",
        "emotion": "neutral",
        "tone": "calm, polite",
        "urgency": "low",
    },
    {
        "id": "smoke_cancel_angry",
        "audio_path": "synthetic/cancel_angry.wav",
        "transcript": "Just cancel my subscription, please.",
        "emotion": "angry",
        "tone": "raised voice, fed up, clipping words",
        "urgency": "high",
    },
    {
        "id": "smoke_fine_calm",
        "audio_path": "synthetic/fine_calm.wav",
        "transcript": "Yeah, I guess that works for me.",
        "emotion": "neutral",
        "tone": "relaxed, agreeable",
        "urgency": "low",
    },
    {
        "id": "smoke_fine_hesitant",
        "audio_path": "synthetic/fine_hesitant.wav",
        "transcript": "Yeah, I guess that works for me.",
        "emotion": "uncertain",
        "tone": "long pause, sigh, hesitant",
        "urgency": "medium",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate emotion-conditioned distillation targets via local oMLX.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="oMLX OpenAI-compatible base URL.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OMLX_API_KEY", "omlx-local"),
        help="oMLX API key (or set OMLX_API_KEY env var).",
    )
    parser.add_argument(
        "--model",
        default="mlx-community--Qwen4-35B-A3B-oQ8e-mtp",
        help="Teacher model ID hosted on oMLX.",
    )
    parser.add_argument("--input", type=Path, help="Input JSONL with id, audio_path, transcript, emotion, tone.")
    parser.add_argument("--output", type=Path, help="Output JSONL path (resumable).")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel worker threads (match oMLX scheduler slots).")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max generated tokens per response.")
    parser.add_argument("--temperature", type=float, default=0.4, help="Sampling temperature.")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP request timeout in seconds.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        default=True,
        help="Disable verbose <think> chains for crisp voice-agent targets (default: True).",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run 4 built-in emotion minimal-pair prompts.")
    return parser.parse_args()


_THREAD_LOCAL = threading.local()


def _get_conn(parsed: urllib.parse.ParseResult, timeout: int) -> http.client.HTTPConnection:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is None:
        cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
        _THREAD_LOCAL.conn = conn
    return conn


def _reset_conn() -> None:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _THREAD_LOCAL.conn = None


def call_omlx(
    base_url: str,
    api_key: str,
    model: str,
    record: dict[str, Any],
    max_tokens: int,
    temperature: float,
    timeout: int,
    disable_thinking: bool,
    max_retries: int = 8,
) -> dict[str, Any]:
    emotion = record.get("emotion", "neutral")
    tone = record.get("tone", "conversational")
    pace = record.get("pace", "normal")
    urgency = record.get("urgency", "low")
    transcript = record["transcript"]

    user_msg = (
        f"[ACOUSTIC_CUE: emotion={emotion}; tone={tone}; pace={pace}; urgency={urgency}]\n"
        f"User said: \"{transcript}\""
    )
    if record.get("context"):
        user_msg = f"Context: {record['context']}\n" + user_msg

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    parsed = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    path = parsed.path or "/v1/chat/completions"
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Connection": "keep-alive",
    }

    last_exc: Exception | None = None
    body: dict[str, Any] | None = None
    elapsed = 0.0
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            conn = _get_conn(parsed, timeout)
            conn.request("POST", path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            elapsed = time.perf_counter() - t0
            if resp.status == 200:
                body = json.loads(raw.decode("utf-8"))
                break
            err_msg = raw.decode("utf-8", errors="replace")[:200]
            if resp.status in (409, 429, 500, 502, 503, 504):
                _reset_conn()
                last_exc = RuntimeError(f"HTTP {resp.status}: {err_msg}")
                time.sleep(min(2.0 * (attempt + 1), 15.0))
                continue
            raise RuntimeError(f"HTTP {resp.status}: {err_msg}")
        except Exception as exc:
            _reset_conn()
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 * (attempt + 1), 15.0))
                continue
            raise

    if body is None:
        raise last_exc or RuntimeError("Empty response from oMLX")

    choice = body["choices"][0]["message"]
    content = (choice.get("content") or "").strip()
    usage = body.get("usage") or {}
    user_state_tag = (
        f'<user_state emotion="{emotion}" tone="{tone}" pace="{pace}" urgency="{urgency}" lang="en" />'
    )

    return {
        "id": record["id"],
        "audio_path": record.get("audio_path"),
        "transcript": transcript,
        "emotion": emotion,
        "tone": tone,
        "urgency": urgency,
        "user_state_tag": user_state_tag,
        "teacher_model": model,
        "teacher_response": content,
        "student_target": f"{user_state_tag}\n{content}",
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_s": round(elapsed, 3),
    }


def run_smoke_test(args: argparse.Namespace) -> None:
    print(f"Running 4 minimal-pair emotion prompts against {args.base_url} ({args.model})...\n")
    total_tokens = 0
    t_start = time.perf_counter()

    for rec in SMOKE_TEST_PAIRS:
        res = call_omlx(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            record=rec,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            disable_thinking=args.disable_thinking,
        )
        comp_toks = res["completion_tokens"] or 0
        total_tokens += comp_toks
        tps = comp_toks / res["latency_s"] if res["latency_s"] > 0 and comp_toks else 0.0
        print(f"--- [{res['id']}] ({res['emotion']} / {res['tone']}) | {res['latency_s']:.2f}s | {tps:.1f} tok/s ---")
        print(f"Transcript: \"{res['transcript']}\"")
        print(f"Teacher:    {res['teacher_response']}\n")

    wall = time.perf_counter() - t_start
    print(f"Smoke test complete: 4/4 succeeded in {wall:.2f}s ({total_tokens} completion tokens).")


def run_batch(args: argparse.Namespace) -> None:
    if not args.input or not args.output:
        sys.exit("Error: --input and --output are required unless --smoke-test is set.")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])
        print(f"Resuming: found {len(done_ids)} already-completed records in {args.output}")

    pending: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["id"] not in done_ids:
                pending.append(rec)

    print(f"Queued {len(pending)} records (concurrency={args.concurrency}, model={args.model})")
    if not pending:
        return

    t0 = time.perf_counter()
    completed = 0
    errors = 0
    total_comp_tokens = 0
    lock = threading.Lock()
    work_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for rec in pending:
        work_q.put(rec)
    for _ in range(args.concurrency):
        work_q.put(None)

    with args.output.open("a", encoding="utf-8") as out_f:
        def worker() -> None:
            nonlocal completed, errors, total_comp_tokens
            try:
                while True:
                    rec = work_q.get()
                    if rec is None:
                        return
                    try:
                        res = call_omlx(
                            args.base_url,
                            args.api_key,
                            args.model,
                            rec,
                            args.max_tokens,
                            args.temperature,
                            args.timeout,
                            args.disable_thinking,
                        )
                        line = json.dumps(res, ensure_ascii=False) + "\n"
                        with lock:
                            out_f.write(line)
                            out_f.flush()
                            completed += 1
                            total_comp_tokens += res["completion_tokens"] or 0
                            done_now = completed + errors
                            if done_now % 50 == 0 or done_now == len(pending):
                                elapsed = time.perf_counter() - t0
                                rate = completed / elapsed if elapsed > 0 else 0.0
                                tps = total_comp_tokens / elapsed if elapsed > 0 else 0.0
                                eta_min = ((len(pending) - done_now) / rate / 60.0) if rate > 0 else 0.0
                                print(
                                    f"Progress: {completed}/{len(pending)} done ({errors} errors) | "
                                    f"{rate:.2f} ex/s | {tps:.1f} tok/s | ETA: {eta_min:.1f} min"
                                )
                    except Exception as exc:
                        with lock:
                            errors += 1
                            print(f"[WARN] Record {rec['id']} error: {exc}", file=sys.stderr)
            finally:
                _reset_conn()

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
    else:
        run_batch(args)


if __name__ == "__main__":
    main()
