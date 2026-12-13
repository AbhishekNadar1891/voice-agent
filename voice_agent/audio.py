"""Audio plumbing: PCM conversion, voice activity detection, end-of-turn detection, sentence chunking."""
from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000          # what the browser sends and Whisper wants
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2  # int16 mono


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def rms(frame: bytes) -> float:
    x = pcm16_to_float(frame)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


# ---- voice activity detection -------------------------------------------------------
class EnergyVAD:
    """Loudness with an adaptive noise floor. No dependencies; fine with headphones in a quiet room."""

    def __init__(self, ratio: float = 3.0, min_level: float = 0.01, adapt: float = 0.05):
        self.ratio, self.min_level, self.adapt = ratio, min_level, adapt
        self.floor = min_level / ratio

    def __call__(self, frame: bytes) -> bool:
        level = rms(frame)
        speech = level > max(self.min_level, self.floor * self.ratio)
        if not speech:  # only learn the floor from non-speech
            self.floor = (1 - self.adapt) * self.floor + self.adapt * level
        return speech


class WebRtcVAD:
    """Google's WebRTC VAD (pip install webrtcvad-wheels). More robust to background noise."""

    def __init__(self, aggressiveness: int = 2):
        import webrtcvad
        self.vad = webrtcvad.Vad(aggressiveness)

    def __call__(self, frame: bytes) -> bool:
        return self.vad.is_speech(frame, SAMPLE_RATE)


def make_vad(kind: str = "auto") -> Callable[[bytes], bool]:
    if kind in ("auto", "webrtc"):
        try:
            return WebRtcVAD()
        except ImportError:
            if kind == "webrtc":
                raise
    return EnergyVAD()


# ---- end-of-turn detection ------------------------------------------------------------
@dataclass
class EndpointEvent:
    kind: str                     # "speech_start" | "speech_end"
    audio: bytes = b""            # whole utterance for speech_end
    last_speech_time: float = 0.0 # wall clock of the last voiced frame (latency starts here)


@dataclass
class Endpointer:
    """Turns a stream of 20 ms frames into utterances.

    speech starts after `start_ms` of voiced frames; it ends after `end_silence_ms` of silence.
    The silence wait is the biggest single piece of voice latency, so it is a tunable knob.
    """
    vad: Callable[[bytes], bool]
    start_ms: int = 60
    end_silence_ms: int = 600
    preroll_ms: int = 200
    max_utterance_ms: int = 15_000
    clock: Callable[[], float] = time.perf_counter

    in_speech: bool = field(default=False, init=False)
    _voiced_run: int = field(default=0, init=False)
    _silent_run: int = field(default=0, init=False)
    _buf: bytearray = field(default_factory=bytearray, init=False)
    _pre: deque = field(default=None, init=False)
    _last_voiced: float = field(default=0.0, init=False)

    def __post_init__(self):
        self._pre = deque(maxlen=max(1, self.preroll_ms // FRAME_MS))

    def reset(self) -> None:
        self.in_speech = False
        self._voiced_run = self._silent_run = 0
        self._buf.clear()
        self._pre.clear()

    def feed(self, frame: bytes) -> EndpointEvent | None:
        voiced = self.vad(frame)
        now = self.clock()
        if not self.in_speech:
            self._pre.append(frame)
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run * FRAME_MS >= self.start_ms:
                self.in_speech = True
                self._silent_run = 0
                self._buf = bytearray(b"".join(self._pre))
                self._last_voiced = now
                return EndpointEvent("speech_start")
            return None

        self._buf.extend(frame)
        if voiced:
            self._silent_run = 0
            self._last_voiced = now
        else:
            self._silent_run += 1
        too_long = len(self._buf) // 2 * 1000 // SAMPLE_RATE >= self.max_utterance_ms
        if self._silent_run * FRAME_MS >= self.end_silence_ms or too_long:
            audio = bytes(self._buf)
            last = self._last_voiced
            self.reset()
            return EndpointEvent("speech_end", audio, last)
        return None


# ---- streaming text -> TTS-sized pieces ------------------------------------------------
_SENT_END = re.compile(r"(?<=[.!?।])\s+")


class SentenceChunker:
    """Collects streamed LLM text and releases it a sentence at a time, so speech can start early.

    A long clause is released at a comma once it passes `soft_limit` characters.
    """

    def __init__(self, min_chars: int = 12, soft_limit: int = 90):
        self.min_chars, self.soft_limit = min_chars, soft_limit
        self.buf = ""

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            parts = _SENT_END.split(self.buf, maxsplit=1)
            if len(parts) == 2 and len(parts[0].strip()) >= self.min_chars:
                out.append(parts[0].strip())
                self.buf = parts[1]
                continue
            if len(self.buf) > self.soft_limit and "," in self.buf[self.min_chars:]:
                cut = self.buf.rfind(",") + 1
                out.append(self.buf[:cut].strip())
                self.buf = self.buf[cut:]
                continue
            break
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []
