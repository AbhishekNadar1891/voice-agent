import json
import struct
import threading

from conftest import quiet, tone
from voice_agent.agent import Agent
from voice_agent.audio import FRAME_BYTES, EnergyVAD, Endpointer, SentenceChunker
from voice_agent.baseline import RuleBasedLLM
from voice_agent.pipeline import VoicePipeline
from voice_agent.stt import FakeSTT
from voice_agent.tts import ToneTTS


def frames(pcm: bytes):
    return [pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)]


def test_energy_vad_separates_tone_from_silence():
    vad = EnergyVAD()
    assert not any(vad(f) for f in frames(quiet(400)))
    assert all(vad(f) for f in frames(tone(200)))


def test_endpointer_emits_start_and_end_with_preroll():
    ep = Endpointer(EnergyVAD(), end_silence_ms=300)
    events = [e for f in frames(quiet(300) + tone(500) + quiet(400)) if (e := ep.feed(f))]
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    dur_ms = len(events[1].audio) / 2 / 16
    assert 500 <= dur_ms <= 500 + 200 + 300 + 40  # speech + preroll + silence tail


def test_endpointer_ignores_short_pause_and_splits_long_one():
    ep = Endpointer(EnergyVAD(), end_silence_ms=400)
    pcm = tone(300) + quiet(200) + tone(300) + quiet(500) + tone(300) + quiet(500)
    events = [e for f in frames(pcm) if (e := ep.feed(f))]
    assert [e.kind for e in events] == ["speech_start", "speech_end", "speech_start", "speech_end"]


def test_sentence_chunker_streams_sentences():
    c = SentenceChunker()
    out = []
    for piece in ["Theek hai, do butter ", "naan add kar diye. Aur ", "kuch chahiye? Delivery ya pickup?"]:
        out += c.push(piece)
    out += c.flush()
    assert out == ["Theek hai, do butter naan add kar diye.", "Aur kuch chahiye?", "Delivery ya pickup?"]


def test_sentence_chunker_cuts_long_clause_at_comma():
    c = SentenceChunker(soft_limit=40)
    out = c.push("You have two butter naan, one dal makhani, one jeera rice and")
    assert out and out[0].endswith(",")


def test_pipeline_turn_timings_and_audio(menu):
    agent = Agent(RuleBasedLLM(menu), menu)
    agent.greeting()
    pipe = VoicePipeline(FakeSTT(["do butter naan aur ek dal makhani"]), agent, ToneTTS())
    audio, events = [], []
    import time
    t = pipe.run_turn(tone(500), time.perf_counter() - 0.6, on_audio=lambda r, p: audio.append(p),
                      on_event=events.append)
    assert t.transcript.startswith("do butter naan")
    assert t.tool_calls == 2 and audio
    assert t.voice_to_voice_ms >= 600 and t.endpoint_wait_ms >= 600
    assert t.sentences[0] == "Added 2 x Butter Naan."
    assert [e["type"] for e in events][-2:] == ["order", "timing"]
    assert agent.order.subtotal == 120 + 210


def test_pipeline_barge_in_stops_audio(menu):
    agent = Agent(RuleBasedLLM(menu), menu)
    cancel = threading.Event()
    chunks = []

    def on_audio(rate, pcm):
        chunks.append(pcm)
        cancel.set()  # caller starts talking after the first chunk

    t = VoicePipeline(FakeSTT(), agent, ToneTTS()).run_text_turn(
        "ek coke aur ek lassi", on_audio=on_audio, cancel=cancel)
    assert len(chunks) == 1 and t.interrupted


def test_server_typed_and_spoken_turns(monkeypatch):
    monkeypatch.setenv("VOICE_AGENT_PROVIDER", "rules")
    monkeypatch.setenv("VOICE_AGENT_STT", "none")
    monkeypatch.setenv("VOICE_AGENT_TTS", "tone")
    monkeypatch.setenv("VOICE_AGENT_VAD", "energy")
    monkeypatch.setenv("VOICE_AGENT_END_SILENCE_MS", "300")
    from fastapi.testclient import TestClient
    from voice_agent import server
    server._models.clear()
    client = TestClient(server.app)

    def until(ws, kind):
        got = []
        while True:
            m = ws.receive()
            if m.get("bytes"):
                rate = struct.unpack("<I", m["bytes"][:4])[0]
                assert rate == 16_000
                continue
            j = json.loads(m["text"])
            got.append(j)
            if j["type"] == kind:
                return got

    with client.websocket_connect("/ws") as ws:
        assert until(ws, "bot_text")[0]["text"].startswith("Namaste")
        ws.send_text(json.dumps({"type": "text", "text": "ek coke"}))
        order = [m for m in until(ws, "timing") if m["type"] == "order"][0]["order"]
        assert order["lines"][0]["item"] == "coke"

        server._models["stt"].texts.append("do lassi")  # what the fake STT will "hear"
        ws.send_bytes(quiet(200) + tone(600) + quiet(500))
        msgs = until(ws, "timing")
        assert {"type": "transcript", "text": "do lassi"} in msgs
        final = [m for m in msgs if m["type"] == "order"][0]["order"]
        assert {l["item"]: l["qty"] for l in final["lines"]} == {"coke": 1, "sweet_lassi": 2}
