import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from voice_agent.menu import Menu  # noqa: E402


@pytest.fixture
def menu():
    return Menu.load()


def tone(ms: int, freq: float = 300.0, amp: float = 0.3, rate: int = 16_000) -> bytes:
    t = np.arange(rate * ms // 1000) / rate
    return (amp * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16).tobytes()


def quiet(ms: int, rate: int = 16_000) -> bytes:
    return np.zeros(rate * ms // 1000, dtype=np.int16).tobytes()
