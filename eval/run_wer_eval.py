"""Speech-to-text accuracy on your recorded clips, for several Whisper settings.

Word error rate (WER) alone is misleading for Hinglish: Whisper often writes Hindi words in
Devanagari, which counts as 100% wrong against a Roman-script reference even when it heard
correctly. So two more columns:
  - order accuracy: do the items and quantities pulled from the transcript match the ones in the
    reference? (the thing that actually matters for taking an order)
  - Devanagari share: how many transcripts came back in Hindi script.

    python eval/record_clips.py
    python eval/run_wer_eval.py --model large-v3-turbo
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import wave
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.baseline import RuleBasedLLM  # noqa: E402
from voice_agent.menu import Menu, normalise  # noqa: E402
from voice_agent.stt import WhisperSTT, menu_prompt  # noqa: E402

HERE = Path(__file__).parent
DEVANAGARI = range(0x0900, 0x0980)
SETTINGS = [  # (label, language, use menu prompt)
    ("auto", None, False),
    ("auto + menu prompt", None, True),
    ("en", "en", False),
    ("en + menu prompt", "en", True),
    ("hi + menu prompt", "hi", True),
]


def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16_000 and w.getnchannels() == 1, f"{path} must be 16 kHz mono"
        return w.readframes(w.getnframes())


def is_devanagari(text: str) -> bool:
    return any(ord(c) in DEVANAGARI for c in text)


def order_slots(parser: RuleBasedLLM, text: str) -> list[tuple]:
    return sorted((item, qty or 1, size) for item, qty, size in parser._find_items(normalise(text)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or args.model

    rows = [r for r in csv.DictReader(open(HERE / "clips" / "prompts.csv", encoding="utf-8"))
            if (HERE / "clips" / f"{r['id']}.wav").exists()]
    if not rows:
        sys.exit("No clips found. Record them first: python eval/record_clips.py")
    audio = {r["id"]: read_wav(HERE / "clips" / f"{r['id']}.wav") for r in rows}
    menu = Menu.load()
    parser = RuleBasedLLM(menu)
    prompt = menu_prompt(menu)

    table = []
    examples = []
    for label, lang, use_prompt in SETTINGS:
        stt = WhisperSTT(model_size=args.model, device=args.device, language=lang,
                         initial_prompt=prompt if use_prompt else None)
        for group in ("en", "hinglish"):
            grp = [r for r in rows if r["lang"] == group]
            if not grp:
                continue
            refs, hyps, slot_ok, deva, secs = [], [], 0, 0, 0.0
            for r in grp:
                t0 = time.perf_counter()
                hyp = stt.transcribe(audio[r["id"]])
                secs += time.perf_counter() - t0
                refs.append(normalise(r["text"]))
                hyps.append(normalise(hyp) or "<empty>")
                ref_slots = order_slots(parser, r["text"])
                slot_ok += ref_slots == order_slots(parser, hyp)
                deva += is_devanagari(hyp)
                examples.append((label, r["id"], r["text"], hyp))
            table.append({"setting": label, "group": group, "n": len(grp),
                          "wer": jiwer.wer(refs, hyps), "slot_acc": slot_ok / len(grp),
                          "devanagari": deva / len(grp), "sec_per_clip": secs / len(grp)})
        del stt

    lines = [f"# Speech-to-text: faster-whisper {args.model}", "",
             f"{len(rows)} clips recorded by the author ({sum(r['lang'] == 'en' for r in rows)} English, "
             f"{sum(r['lang'] == 'hinglish' for r in rows)} Hinglish). Greedy decoding.", "",
             "| Setting | Clips | WER | Order items+qty correct | Came back in Devanagari | s/clip |",
             "|---|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['setting']} · {t['group']} | {t['n']} | {t['wer']:.1%} | {t['slot_acc']:.0%} | "
                     f"{t['devanagari']:.0%} | {t['sec_per_clip']:.2f} |")
    lines += ["", "### Transcripts", "", "| Setting | Clip | Said | Heard |", "|---|---|---|---|"]
    lines += [f"| {s} | {i} | {ref} | {hyp} |" for s, i, ref, hyp in examples]
    md = "\n".join(lines) + "\n"
    (HERE.parent / "docs" / f"EVAL_STT_{tag}.md").write_text(md, encoding="utf-8")
    print(md.split("### Transcripts")[0])


if __name__ == "__main__":
    main()
