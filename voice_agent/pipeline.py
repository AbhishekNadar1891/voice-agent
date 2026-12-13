"""One voice turn: caller audio -> transcript -> streamed reply -> streamed speech, with timings.

Latency is measured from the caller's last voiced frame to the first reply audio leaving the
server. It includes the end-of-turn silence wait, which is the part callers feel most.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .agent import Agent
from .audio import SentenceChunker
from .stt import STT
from .tts import TTS


@dataclass
class TurnTiming:
    endpoint_wait_ms: float = 0.0     # last voiced frame -> end-of-turn detected
    stt_ms: float = 0.0               # transcription time
    llm_first_text_ms: float = 0.0    # transcript ready -> first reply text (includes tool rounds)
    first_sentence_ms: float = 0.0    # transcript ready -> first full sentence ready for TTS
    tts_first_audio_ms: float = 0.0   # that sentence -> its first audio chunk
    voice_to_voice_ms: float = 0.0    # last voiced frame -> first audio out (the headline number)
    tool_calls: int = 0
    interrupted: bool = False
    transcript: str = ""
    reply: str = ""
    sentences: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


class VoicePipeline:
    def __init__(self, stt: STT, agent: Agent, tts: TTS, clock: Callable[[], float] = time.perf_counter):
        self.stt, self.agent, self.tts, self.clock = stt, agent, tts, clock

    def run_turn(self, audio: bytes, last_speech_time: float, on_audio: Callable[[int, bytes], None],
                 on_event: Callable[[dict], None] | None = None,
                 cancel: threading.Event | None = None) -> TurnTiming:
        on_event = on_event or (lambda e: None)
        cancel = cancel or threading.Event()
        t = TurnTiming()
        ms = lambda a, b: round((b - a) * 1000, 1)

        t_start = self.clock()
        t.endpoint_wait_ms = ms(last_speech_time, t_start)
        text = self.stt.transcribe(audio)
        t_stt = self.clock()
        t.stt_ms = ms(t_start, t_stt)
        t.transcript = text
        on_event({"type": "transcript", "text": text})
        if not text.strip():
            return t
        return self._reply(text, t, t_stt, last_speech_time, on_audio, on_event, cancel)

    def run_text_turn(self, text: str, on_audio: Callable[[int, bytes], None],
                      on_event: Callable[[dict], None] | None = None,
                      cancel: threading.Event | None = None) -> TurnTiming:
        """Same as run_turn but starting from a transcript (typed input, or STT measured separately)."""
        t = TurnTiming(transcript=text)
        now = self.clock()
        return self._reply(text, t, now, now, on_audio, on_event or (lambda e: None), cancel or threading.Event())

    def _reply(self, text, t, t_stt, last_speech_time, on_audio, on_event, cancel) -> TurnTiming:
        ms = lambda a, b: round((b - a) * 1000, 1)
        chunker = SentenceChunker()
        first_text = first_audio = None
        n_tools_before = sum(len(r.tool_calls) for r in self.agent.turns)

        def speak(sentence: str) -> None:
            nonlocal first_audio
            if not t.sentences:
                t.first_sentence_ms = ms(t_stt, self.clock())
            t.sentences.append(sentence)
            on_event({"type": "bot_text", "text": sentence})
            t_tts = self.clock()
            for rate, pcm in self.tts.synthesize(sentence):
                if cancel.is_set():
                    return
                if first_audio is None:
                    first_audio = self.clock()
                    t.tts_first_audio_ms = ms(t_tts, first_audio)
                    t.voice_to_voice_ms = ms(last_speech_time, first_audio)
                on_audio(rate, pcm)

        for delta in self.agent.respond(text, cancel=cancel):
            if first_text is None:
                first_text = self.clock()
                t.llm_first_text_ms = ms(t_stt, first_text)
            for sentence in chunker.push(delta):
                speak(sentence)
                if cancel.is_set():
                    break
            if cancel.is_set():
                break
        if not cancel.is_set():
            for sentence in chunker.flush():
                speak(sentence)

        t.interrupted = cancel.is_set()
        t.reply = " ".join(t.sentences)
        t.tool_calls = sum(len(r.tool_calls) for r in self.agent.turns) - n_tools_before
        on_event({"type": "order", "order": self.agent.order.summary()})
        on_event({"type": "timing", "timing": t.as_dict()})
        return t
