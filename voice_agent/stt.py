"""Speech-to-text with faster-whisper.

Hinglish is the hard part: Whisper either writes Hindi words in Devanagari (language='hi'),
tries to translate them into English (language='en'), or guesses per clip (language=None).
`initial_prompt` with the menu's item names nudges it towards spelling dishes correctly.
eval/run_wer_eval.py measures each setting.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .audio import pcm16_to_float


class STT(Protocol):
    def transcribe(self, pcm16: bytes) -> str: ...


def menu_prompt(menu) -> str:
    names = ", ".join(i.name for i in menu.items.values())
    return f"Phone order at an Indian restaurant. Menu: {names}. Half, full, delivery, pickup."


@dataclass
class WhisperSTT:
    model_size: str = os.getenv("VOICE_AGENT_STT_MODEL", "large-v3-turbo")
    device: str = os.getenv("VOICE_AGENT_STT_DEVICE", "auto")
    compute_type: str = os.getenv("VOICE_AGENT_STT_COMPUTE", "default")
    language: str | None = os.getenv("VOICE_AGENT_STT_LANG") or None
    initial_prompt: str | None = None
    beam_size: int = 1  # greedy: noticeably faster, small accuracy cost on short utterances

    def __post_init__(self):
        from faster_whisper import WhisperModel  # heavy import; only when used
        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)

    def transcribe(self, pcm16: bytes) -> str:
        audio = pcm16_to_float(pcm16)
        if audio.size == 0:
            return ""
        segments, _info = self.model.transcribe(
            audio, language=self.language, beam_size=self.beam_size,
            initial_prompt=self.initial_prompt, condition_on_previous_text=False,
            vad_filter=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()


class FakeSTT:
    """Returns queued transcripts; for tests and the latency harness's pipeline-only mode."""

    def __init__(self, texts: list[str] | None = None, delay_s: float = 0.0):
        self.texts = list(texts or [])
        self.delay_s = delay_s

    def transcribe(self, pcm16: bytes) -> str:
        if self.delay_s:
            import time
            time.sleep(self.delay_s)
        return self.texts.pop(0) if self.texts else ""


def silence(ms: int, rate: int = 16_000) -> bytes:
    return np.zeros(rate * ms // 1000, dtype=np.int16).tobytes()
