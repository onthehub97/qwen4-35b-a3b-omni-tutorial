#!/usr/bin/env python3
"""
Build the Stage 1B Emotion-Conditioned Teacher Distillation Input Manifest (~18,000 examples)
from already-precomputed Stage 1A AuT shards (Expresso + CREMA-D + RAVDESS + LibriSpeech).

Creates:
  - ~14,040 single-turn emotion-aware voice-agent prompts
  - ~3,960 multi-turn (text-history + tool-context + audio-last-turn) prompts
    so SwiGLU & frozen Qwen4 experience non-empty Gated DeltaNet states and
    real voice-agent / tool-calling context.

Every record preserves `feat_shard`, `feat_key`, and `num_audio_tokens` from
Stage 1A so zero audio re-encoding is required.

Usage:
    python3 scripts/build_stage1b_distill_manifest.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


CLEAN_EMOTION_MAP = {
    "essentials": "neutral",
    "longform": "neutral",
    "emphasis": "neutral",
    "singing": "happy",
}


def compute_pace(text: str, dur_s: float) -> str:
    words = len([w for w in text.split() if any(c.isalnum() for c in w)])
    wps = words / max(0.3, float(dur_s))
    if wps >= 3.3:
        return "fast"
    if wps <= 1.9:
        return "slow"
    return "normal"


URGENCY_BY_EMOTION = {
    "angry": "high",
    "fearful": "high",
    "disgust": "medium",
    "confused": "medium",
    "sad": "medium",
    "surprised": "medium",
    "happy": "low",
    "calm": "low",
    "neutral": "low",
}

SINGLE_TURN_AGENT_PROMPTS = [
    "Respond naturally as an empathetic, concise voice assistant based on both what the user said and how they sounded.",
    "Reply to the user's spoken message as a helpful voice agent, adapting your tone to their vocal emotion.",
    "Listen to the user and give a concise, natural spoken response appropriate to their mood and urgency.",
]

MULTI_TURN_SCENARIOS = [
    {
        "domain": "support_billing",
        "history": (
            "User: Hi, I think I was charged twice on my monthly plan.\n"
            "Assistant: I can check that for you right away. Let me pull up your recent billing history.\n"
            'Tool[lookup_billing]: {"status": "duplicate_pending_charge", "amount": "$29.00", "refundable": true}\n'
            "Assistant: I see a duplicate pending charge for twenty-nine dollars. Would you like me to reverse it now?"
        ),
        "tools": "Tools available: refund_charge(amount), escalate_to_human(reason), send_receipt(email)",
    },
    {
        "domain": "appointment_booking",
        "history": (
            "User: Can we move my Thursday appointment to earlier in the week?\n"
            'Tool[check_calendar]: {"slots": ["Tuesday 10:00 AM", "Tuesday 3:30 PM", "Wednesday 11:00 AM"]}\n'
            "Assistant: I have openings on Tuesday at ten or three thirty, or Wednesday at eleven. Which works best?"
        ),
        "tools": "Tools available: book_slot(day, time), cancel_appointment(id), transfer_agent()",
    },
    {
        "domain": "order_delivery",
        "history": (
            "User: Where is my package? It was supposed to arrive yesterday.\n"
            'Tool[track_order]: {"order_id": "ORD-8841", "status": "delayed_in_transit", "eta": "tomorrow 5pm"}\n'
            "Assistant: Your order is currently delayed in transit with an updated arrival of tomorrow by five. I can keep watching it or issue a shipping credit."
        ),
        "tools": "Tools available: issue_credit(order_id, amount), cancel_order(order_id), escalate_to_human(reason)",
    },
    {
        "domain": "account_cancellation",
        "history": (
            "User: I've been having trouble getting my account settings updated all week.\n"
            'Tool[get_account]: {"tier": "Pro", "open_tickets": 2, "renewal_date": "next Monday"}\n'
            "Assistant: I see two open tickets on your Pro account before Monday's renewal. How would you like to proceed?"
        ),
        "tools": "Tools available: cancel_subscription(account_id), pause_subscription(days), escalate_to_human(reason)",
    },
    {
        "domain": "general_assistant",
        "history": (
            "User: Hey, can you help me organize my afternoon? I've got way too much going on.\n"
            "Assistant: Of course. Tell me what's top of mind first and we'll take it one step at a time."
        ),
        "tools": "Tools available: create_reminder(title, time), set_timer(minutes)",
    },
]


def main() -> None:
    rng = random.Random(2026)
    s1a_train = REPO_ROOT / "data" / "stage1a_en" / "train_aut.jsonl"
    s1a_eval = REPO_ROOT / "data" / "stage1a_en" / "eval_aut.jsonl"
    out_dir = REPO_ROOT / "data" / "stage1b_distill"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = [json.loads(l) for l in s1a_train.read_text().splitlines() if l.strip()]
    eval_recs = [json.loads(l) for l in s1a_eval.read_text().splitlines() if l.strip()]

    by_src: dict[str, list[dict]] = {}
    for r in train_recs:
        if r["source"] in ("expresso", "crema_d", "ravdess"):
            by_src.setdefault(r["source"], []).append(r)

    for items in by_src.values():
        rng.shuffle(items)

    # Pool: all Expresso (~11.4K) + 3,500 CREMA-D + 1,000 RAVDESS + ~2,024 conversational LibriSpeech short clips
    ls_short = [
        r for r in train_recs
        if r["source"] == "librispeech" and 2.0 <= float(r["duration_s"]) <= 8.0
    ]
    rng.shuffle(ls_short)

    pool: list[dict] = []
    pool.extend(by_src.get("expresso", []))
    pool.extend(by_src.get("crema_d", [])[:3500])
    pool.extend(by_src.get("ravdess", [])[:1000])
    pool.extend(ls_short[:2024])
    rng.shuffle(pool)

    distill_inputs: list[dict] = []
    n_multi = int(len(pool) * 0.22)  # ~22% multi-turn (text history + audio last turn)

    for idx, rec in enumerate(pool):
        raw_emo = rec.get("emotion", "neutral")
        emo = CLEAN_EMOTION_MAP.get(raw_emo, raw_emo)
        style = rec.get("style", "conversational")
        pace = compute_pace(rec.get("transcript", ""), rec.get("duration_s", 3.0))
        urg = URGENCY_BY_EMOTION.get(emo, "low")
        if pace == "fast" and urg == "low":
            urg = "medium"
        is_multi = idx < n_multi

        if is_multi:
            scen = rng.choice(MULTI_TURN_SCENARIOS)
            context = f"{scen['tools']}\n\nPrior conversation:\n{scen['history']}"
            student_prompt = (
                f"{scen['tools']}\n\nPrior conversation:\n{scen['history']}\n\n"
                "Respond naturally to the user's latest spoken turn above (taking their vocal emotion and pace into account)."
            )
            task_type = "distill_multiturn"
        else:
            context = ""
            student_prompt = rng.choice(SINGLE_TURN_AGENT_PROMPTS)
            task_type = "distill_single"

        distill_inputs.append(
            {
                "id": f"d1b_{rec['id']}",
                "orig_id": rec["id"],
                "source": rec["source"],
                "task": task_type,
                "audio_path": rec["audio_path"],
                "feat_shard": rec["feat_shard"],
                "feat_key": rec["feat_key"],
                "num_audio_tokens": rec["num_audio_tokens"],
                "duration_s": rec["duration_s"],
                "transcript": rec["transcript"],
                "emotion": emo,
                "tone": style,
                "pace": pace,
                "urgency": urg,
                "context": context,
                "student_prompt": student_prompt,
            }
        )

    # Also build a 120-clip held-out distillation eval set from Stage 1A eval emotional clips
    eval_pool = [r for r in eval_recs if r["source"] in ("expresso", "crema_d", "ravdess")]
    rng.shuffle(eval_pool)
    eval_inputs: list[dict] = []
    for idx, rec in enumerate(eval_pool[:120]):
        raw_emo = rec.get("emotion", "neutral")
        emo = CLEAN_EMOTION_MAP.get(raw_emo, raw_emo)
        style = rec.get("style", "conversational")
        pace = compute_pace(rec.get("transcript", ""), rec.get("duration_s", 3.0))
        urg = URGENCY_BY_EMOTION.get(emo, "low")
        eval_inputs.append(
            {
                "id": f"d1b_ev_{rec['id']}",
                "orig_id": rec["id"],
                "source": rec["source"],
                "task": "distill_single",
                "audio_path": rec["audio_path"],
                "feat_shard": rec["feat_shard"],
                "feat_key": rec["feat_key"],
                "num_audio_tokens": rec["num_audio_tokens"],
                "duration_s": rec["duration_s"],
                "transcript": rec["transcript"],
                "emotion": emo,
                "tone": style,
                "pace": pace,
                "urgency": urg,
                "context": "",
                "student_prompt": SINGLE_TURN_AGENT_PROMPTS[0],
            }
        )

    tr_path = out_dir / "distill_inputs_train.jsonl"
    ev_path = out_dir / "distill_inputs_eval.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for r in distill_inputs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with ev_path.open("w", encoding="utf-8") as f:
        for r in eval_inputs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Built Stage 1B distillation manifests:")
    print(f"  Train inputs: {len(distill_inputs)} ({n_multi} multi-turn, {len(distill_inputs) - n_multi} single-turn) -> {tr_path}")
    print(f"  Eval inputs:  {len(eval_inputs)} -> {ev_path}")


if __name__ == "__main__":
    main()
