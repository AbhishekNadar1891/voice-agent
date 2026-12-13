"""Text-to-speech. Each engine yields (sample_rate, int16 PCM bytes) chunks for one sentence."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np


class TTS(Protocol):
    def synthesize(self, text: str) -> Iterator[tuple[int, bytes]]: ...


class PiperTTS:
    """Piper: small, fast, CPU-friendly ONNX voices.

    Download a voice once:  python -m piper_tts.download_voices en_US-lessac-medium --download-dir voices
    For Hindi-accented output try hi_IN-pratham-medium (expects Devanagari text).
    """

    def __init__(self, voice: str | None = None, voices_dir: str | None = None, use_cuda: bool = False):
        try:
            from piper_tts import PiperVoice
        except ImportError:  # older piper-tts releases
            from piper import PiperVoice
        voice = voice or os.getenv("VOICE_AGENT_TTS_VOICE", "en_US-lessac-medium")
        voices_dir = Path(voices_dir or os.getenv("VOICE_AGENT_VOICES_DIR", "voices"))
        model_path = voices_dir / f"{voice}.onnx"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper voice not found at {model_path}. Run: python -m piper_tts.download_voices "
                f"{voice} --download-dir {voices_dir}")
        self.voice = PiperVoice.load(model_path, use_cuda=use_cuda)

    def synthesize(self, text: str) -> Iterator[tuple[int, bytes]]:
        for chunk in self.voice.synthesize(text):
            yield chunk.sample_rate, chunk.audio_int16_bytes


class KokoroTTS:
    """Kokoro-82M: more natural than Piper, needs PyTorch. lang 'a' = American English, 'h' = Hindi."""

    def __init__(self, voice: str | None = None, lang_code: str | None = None):
        from kokoro import KPipeline
        self.voice = voice or os.getenv("VOICE_AGENT_TTS_VOICE", "af_heart")
        self.pipeline = KPipeline(lang_code=lang_code or os.getenv("VOICE_AGENT_TTS_LANG", "a"))

    def synthesize(self, text: str) -> Iterator[tuple[int, bytes]]:
        for _gs, _ps, audio in self.pipeline(text, voice=self.voice):
            arr = audio.numpy() if hasattr(audio, "numpy") else np.asarray(audio)
            yield 24_000, (np.clip(arr, -1, 1) * 32767).astype(np.int16).tobytes()


class ToneTTS:
    """No-model stand-in: a short beep per sentence, length proportional to the text. Tests and demos."""

    def __init__(self, rate: int = 16_000, ms_per_char: float = 8.0, delay_s: float = 0.0):
        self.rate, self.ms_per_char, self.delay_s = rate, ms_per_char, delay_s

    def synthesize(self, text: str) -> Iterator[tuple[int, bytes]]:
        if self.delay_s:
            import time
            time.sleep(self.delay_s)
        n = int(self.rate * min(4000, max(150, len(text) * self.ms_per_char)) / 1000)
        t = np.arange(n) / self.rate
        wave = 0.15 * np.sin(2 * np.pi * 440 * t) * np.minimum(1, np.minimum(t, t[::-1]) * 50)
        yield self.rate, (wave * 32767).astype(np.int16).tobytes()


def make_tts(kind: str | None = None) -> TTS:
    kind = (kind or os.getenv("VOICE_AGENT_TTS", "piper")).lower()
    if kind == "piper":
        return PiperTTS()
    if kind == "kokoro":
        return KokoroTTS()
    if kind in ("tone", "fake"):
        return ToneTTS()
    raise ValueError(f"Unknown TTS '{kind}'")
