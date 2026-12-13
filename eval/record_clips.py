"""Record your own voice for the WER eval: one 16 kHz mono WAV per line of prompts.csv.

    pip install sounddevice soundfile
    python eval/record_clips.py            # all prompts
    python eval/record_clips.py --only hi  # just the Hinglish ones

Press Enter to start, Enter again to stop. Say the line the way you'd say it on a call:
natural speed, your normal accent. Re-run with --redo ID to re-record one clip.
"""
from __future__ import annotations

import argparse
import csv
import queue
import threading
from pathlib import Path

HERE = Path(__file__).parent / "clips"
RATE = 16_000


def record_until_enter() -> "np.ndarray":
    import numpy as np
    import sounddevice as sd
    q: queue.Queue = queue.Queue()
    stop = threading.Event()

    def cb(indata, frames, t, status):
        q.put(indata.copy())

    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", callback=cb):
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        chunks = []
        while not stop.is_set() or not q.empty():
            try:
                chunks.append(q.get(timeout=0.1))
            except queue.Empty:
                pass
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, dtype="int16")


def main() -> None:
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="prefix filter, e.g. 'hi' or 'en'")
    ap.add_argument("--redo", default=None, help="re-record this clip id")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(HERE / "prompts.csv", encoding="utf-8")))
    for row in rows:
        path = HERE / f"{row['id']}.wav"
        if args.redo and row["id"] != args.redo:
            continue
        if args.only and not row["id"].startswith(args.only):
            continue
        if path.exists() and not args.redo:
            continue
        input(f"\n[{row['id']}] say: \"{row['text']}\"\n  Enter to start...")
        print("  recording... Enter to stop")
        audio = record_until_enter()
        sf.write(path, audio, RATE, subtype="PCM_16")
        print(f"  saved {path.name} ({len(audio) / RATE:.1f} s)")


if __name__ == "__main__":
    main()
