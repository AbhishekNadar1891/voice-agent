"""FastAPI server: browser mic over a WebSocket, replies streamed back as audio.

Protocol on /ws
  client -> server  binary: 16 kHz mono int16 PCM, any chunk size
                    text:   {"type": "text", "text": "..."}   typed turn (no mic needed)
                            {"type": "reset"}
  server -> client  binary: 4-byte little-endian sample rate + int16 PCM
                    text:   {"type": "transcript" | "bot_text" | "order" | "timing" | "stop_audio" | "status", ...}

Run:  uvicorn voice_agent.server:app --port 8000   then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
import threading
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .agent import Agent
from .audio import FRAME_BYTES, Endpointer, make_vad
from .llm import make_llm
from .menu import Menu
from .pipeline import VoicePipeline
from .stt import FakeSTT, WhisperSTT, menu_prompt
from .tts import make_tts

log = logging.getLogger("voice_agent")
WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Tandoor Junction voice agent")
_models: dict = {}
_models_lock = threading.Lock()


def load_models() -> dict:
    """Load STT and TTS once per process (they're the slow part). VOICE_AGENT_STT=none skips Whisper."""
    with _models_lock:
        if not _models:
            menu = Menu.load()
            if os.getenv("VOICE_AGENT_STT", "whisper") == "none":
                stt = FakeSTT()
            else:
                stt = WhisperSTT(initial_prompt=menu_prompt(menu))
            _models.update(menu=menu, stt=stt, tts=make_tts())
        return _models


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


class CallSession:
    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop, models: dict):
        self.ws, self.loop = ws, loop
        self.agent = Agent(make_llm(), models["menu"])
        self.pipeline = VoicePipeline(models["stt"], self.agent, models["tts"])
        self.endpointer = Endpointer(make_vad(os.getenv("VOICE_AGENT_VAD", "auto")),
                                     end_silence_ms=int(os.getenv("VOICE_AGENT_END_SILENCE_MS", "600")))
        self.pending = bytearray()
        self.cancel: threading.Event | None = None
        self.turn_task: asyncio.Future | None = None
        self.bot_speaking = False

    # thread-safe senders (pipeline runs in a worker thread)
    def _send_json(self, msg: dict) -> None:
        asyncio.run_coroutine_threadsafe(self.ws.send_text(json.dumps(msg, ensure_ascii=False)), self.loop)

    def _send_audio(self, rate: int, pcm: bytes) -> None:
        self.bot_speaking = True
        asyncio.run_coroutine_threadsafe(self.ws.send_bytes(struct.pack("<I", rate) + pcm), self.loop)

    async def greet(self) -> None:
        text = self.agent.greeting()
        await self.ws.send_text(json.dumps({"type": "bot_text", "text": text}))
        await asyncio.to_thread(lambda: [self._send_audio(r, p) for r, p in self.pipeline.tts.synthesize(text)])

    async def barge_in(self) -> None:
        if self.cancel is not None and not self.cancel.is_set():
            self.cancel.set()
        if self.bot_speaking:
            await self.ws.send_text(json.dumps({"type": "stop_audio"}))
            self.bot_speaking = False

    def _start_turn(self, fn, *args) -> None:
        self.cancel = threading.Event()
        cancel = self.cancel

        def work():
            try:
                fn(*args, on_audio=self._send_audio, on_event=self._send_json, cancel=cancel)
            except Exception as e:  # keep the call alive on a model error
                log.exception("turn failed")
                self._send_json({"type": "status", "error": str(e)})
        self.turn_task = self.loop.run_in_executor(None, work)

    async def on_audio(self, data: bytes) -> None:
        self.pending.extend(data)
        while len(self.pending) >= FRAME_BYTES:
            frame = bytes(self.pending[:FRAME_BYTES])
            del self.pending[:FRAME_BYTES]
            event = self.endpointer.feed(frame)
            if event is None:
                continue
            if event.kind == "speech_start":
                await self.barge_in()
                await self.ws.send_text(json.dumps({"type": "status", "listening": True}))
            elif event.kind == "speech_end":
                self._start_turn(self.pipeline.run_turn, event.audio, event.last_speech_time)

    async def on_text(self, msg: dict) -> None:
        if msg.get("type") == "text" and msg.get("text", "").strip():
            await self.barge_in()
            self._start_turn(self.pipeline.run_text_turn, msg["text"].strip())
        elif msg.get("type") == "reset":
            await self.barge_in()
            self.agent.reset()
            await self.greet()
        elif msg.get("type") == "playback_done":
            self.bot_speaking = False


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    models = await asyncio.to_thread(load_models)
    session = CallSession(ws, asyncio.get_running_loop(), models)
    await session.greet()
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.on_audio(msg["bytes"])
            elif msg.get("text"):
                await session.on_text(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    finally:
        if session.cancel:
            session.cancel.set()
