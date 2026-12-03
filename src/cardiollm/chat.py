"""Chat with CardioLLM in the terminal, without the API or a frontend.

Run from the project root:   python -m cardiollm.chat

Commands inside the chat
    /ecg <path> [sampling_rate]   attach an ECG file (.npy or .csv) to your next message
    /vitals                       answer a few questions to attach vitals to your next message
    /new                          start a new conversation
    /quit                         exit
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from .agent import CardioAssistant
from .ecg import ECGFormatError, load_ecg_bytes


def _ask_vitals() -> dict:
    q = lambda text, default: input(f"  {text} [{default}]: ").strip() or default  # noqa: E731
    return {
        "age": int(q("age", "55")),
        "sex": q("sex (female/male)", "male"),
        "height_cm": float(q("height cm", "175")),
        "weight_kg": float(q("weight kg", "80")),
        "systolic_bp": int(q("systolic BP", "130")),
        "diastolic_bp": int(q("diastolic BP", "85")),
        "cholesterol": q("cholesterol (normal/above_normal/well_above_normal)", "normal"),
        "glucose": q("glucose (normal/above_normal/well_above_normal)", "normal"),
        "smoker": q("smoker (y/n)", "n").lower().startswith("y"),
        "alcohol": q("regular alcohol (y/n)", "n").lower().startswith("y"),
        "physically_active": q("physically active (y/n)", "y").lower().startswith("y"),
    }


def main() -> None:
    bot = CardioAssistant()
    print("CardioLLM terminal chat. Components:", json.dumps(bot.services.status()))
    print("Commands: /ecg <path> [rate], /vitals, /new, /quit\n")
    thread, ecg, rate, vitals, ecg_name = uuid.uuid4().hex, None, 100, None, "ECG"
    while True:
        text = input("you > ").strip()
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/new":
            thread, ecg, vitals = uuid.uuid4().hex, None, None
            print("(new conversation)\n")
            continue
        if text.startswith("/ecg"):
            parts = text.split()
            try:
                path = Path(parts[1])
                ecg = load_ecg_bytes(path.read_bytes(), path.name)
                ecg_name = path.name
                rate = int(parts[2]) if len(parts) > 2 else 100
                print(f"(ECG {path.name} attached to your next message, {rate} Hz)\n")
            except (IndexError, OSError, ECGFormatError, ValueError) as exc:
                print(f"(could not load ECG: {exc})\n")
            continue
        if text == "/vitals":
            vitals = _ask_vitals()
            print("(vitals attached to your next message)\n")
            continue
        r = bot.ask(thread, text, vitals=vitals, ecg_signal=ecg, sampling_rate=rate, ecg_name=ecg_name)
        ecg, vitals = None, None
        print("\ncardiollm >", r["answer"])
        for s in r["sources"]:
            print(f"   [{s['n']}] {s['title']} ({s['source']})")
        for note in r["safety_notes"]:
            print("   ⚠", note)
        print()


if __name__ == "__main__":
    main()
