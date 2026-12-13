"""Voice-to-voice latency through the real pipeline (VAD -> Whisper -> LLM -> TTS).

Caller audio is synthesised from the scenario turns with Piper, fed through the end-of-turn
detector, and the trailing silence is played in real time so the end-of-turn wait is real.
For each end-of-silence setting it reports p50/p95 per stage and how often a pause inside a
sentence was mistaken for the end of the turn (a "cut-off").

    python eval/run_latency_eval.py --provider ollama --end-silence 400,600,800 --calls 10
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.agent import Agent  # noqa: E402
from voice_agent.audio import FRAME_BYTES, Endpointer, make_vad  # noqa: E402
from voice_agent.llm import make_llm  # noqa: E402
from voice_agent.menu import Menu  # noqa: E402
from voice_agent.pipeline import VoicePipeline  # noqa: E402
from voice_agent.stt import WhisperSTT, menu_prompt  # noqa: E402
from voice_agent.tts import make_tts  # noqa: E402

HERE = Path(__file__).parent
STAGES = ["endpoint_wait_ms", "stt_ms", "llm_first_text_ms", "first_sentence_ms",
          "tts_first_audio_ms", "voice_to_voice_ms"]


def to_16k(rate: int, pcm: bytes) -> bytes:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if rate != 16_000:
        n = int(len(x) * 16_000 / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype(np.int16).tobytes()


def caller_audio(tts, text: str) -> bytes:
    return b"".join(to_16k(r, p) for r, p in tts.synthesize(text))


def pctl(values: list[float], q: int) -> float:
    if not values:
        return float("nan")
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def run(args) -> dict:
    menu = Menu.load()
    stt = WhisperSTT(initial_prompt=menu_prompt(menu))
    reply_tts = make_tts(args.tts)
    caller_tts = make_tts(args.caller_tts)
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    scenarios = [s for s in scenarios if s["lang"] == args.lang][: args.calls]

    # Synthesise caller audio once; reuse for every setting.
    clips = {s["id"]: [caller_audio(caller_tts, t) for t in s["turns"]] for s in scenarios}
    silence_frame = bytes(FRAME_BYTES)
    out = {}
    for end_ms in args.end_silence:
        timings, cutoffs, turns = [], 0, 0
        for s in scenarios:
            agent = Agent(make_llm(args.provider), menu)
            agent.greeting()
            pipe = VoicePipeline(stt, agent, reply_tts)
            ep = Endpointer(make_vad(args.vad), end_silence_ms=end_ms)
            for audio in clips[s["id"]]:
                turns += 1
                events = []
                frames = [audio[i:i + FRAME_BYTES] for i in range(0, len(audio) - FRAME_BYTES + 1, FRAME_BYTES)]
                for f in frames:  # speech itself can go in fast; only the silence wait is timed
                    e = ep.feed(f)
                    if e and e.kind == "speech_end":
                        events.append(e)
                for _ in range(int(1500 / 20)):  # trailing silence, played in real time
                    t0 = time.perf_counter()
                    e = ep.feed(silence_frame)
                    if e and e.kind == "speech_end":
                        events.append(e)
                        break
                    time.sleep(max(0, 0.02 - (time.perf_counter() - t0)))
                if len(events) != 1:
                    cutoffs += 1
                if not events:
                    continue
                last = events[-1]
                whole = b"".join(e.audio for e in events)  # transcribe the full turn either way
                t = pipe.run_turn(whole, last.last_speech_time, on_audio=lambda r, p: None)
                timings.append(t.as_dict())
        out[end_ms] = {"timings": timings, "turns": turns, "cutoffs": cutoffs}
        v2v = [t["voice_to_voice_ms"] for t in timings if t["voice_to_voice_ms"]]
        print(f"end_silence={end_ms} ms: voice-to-voice p50 {pctl(v2v, 50):.0f} ms, "
              f"p95 {pctl(v2v, 95):.0f} ms, cut-offs {cutoffs}/{turns}", flush=True)
    return out


def report(out: dict, args) -> str:
    lines = [f"# Latency: {args.tag}", "",
             f"{args.calls} {args.lang} calls through the full pipeline (STT {WhisperSTT.model_size}, "
             f"LLM provider {args.provider}, reply TTS {args.tts}). Times are on the server: from the "
             "caller's last voiced 20 ms frame to the first reply audio chunk. Network and browser "
             "playback are not included.", ""]
    for end_ms, r in out.items():
        lines += [f"### End-of-turn silence {end_ms} ms", "",
                  f"Cut-offs (a pause mid-sentence ended the turn early): {r['cutoffs']}/{r['turns']} turns", "",
                  "| Stage | p50 ms | p95 ms |", "|---|---|---|"]
        for st in STAGES:
            vals = [t[st] for t in r["timings"] if t[st]]
            lines.append(f"| {st.replace('_ms', '').replace('_', ' ')} | {pctl(vals, 50):.0f} | {pctl(vals, 95):.0f} |")
        tools = [t["tool_calls"] for t in r["timings"]]
        if tools:
            lines.append(f"\nTool calls per turn: mean {statistics.mean(tools):.1f}. Each tool round is an extra LLM call "
                         "before the first word, so it shows up in 'llm first text'.")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--tts", default="piper", help="reply voice")
    ap.add_argument("--caller-tts", default="piper", help="voice used to fake the caller")
    ap.add_argument("--lang", default="en", choices=["en", "hinglish"])
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--end-silence", default="400,600,800")
    ap.add_argument("--vad", default="auto")
    ap.add_argument("--tag", default="local")
    args = ap.parse_args()
    args.end_silence = [int(x) for x in args.end_silence.split(",")]
    out = run(args)
    (HERE / f"results_latency_{args.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    md = report(out, args)
    (HERE.parent / "docs" / f"EVAL_LATENCY_{args.tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
