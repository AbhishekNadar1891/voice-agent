"""LLM clients with streaming tool calls.

All clients take OpenAI-style messages and yield events:
    TextDelta("...")            part of the spoken reply, as soon as the model produces it
    ToolCalls([ToolCall, ...])  the model wants tools run before it continues
Streaming matters for voice: text-to-speech can start on the first sentence while the model
is still writing the second.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol

import httpx


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:8])


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolCalls:
    calls: list[ToolCall]


Event = TextDelta | ToolCalls


class LLMClient(Protocol):
    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[Event]: ...


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        return {"_raw": raw}


class OllamaClient:
    """Local models through Ollama's /api/chat (free, no key). Default: qwen2.5:7b."""

    def __init__(self, model: str | None = None, host: str | None = None,
                 temperature: float = 0.0, num_ctx: int = 8192, timeout: float = 120):
        self.model = model or os.getenv("VOICE_AGENT_MODEL", "qwen2.5:7b")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.timeout = timeout

    @staticmethod
    def _to_ollama(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "",
                            "tool_calls": [{"function": {"name": c["function"]["name"],
                                                         "arguments": _parse_args(c["function"]["arguments"])}}
                                           for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[Event]:
        body = {"model": self.model, "messages": self._to_ollama(messages), "tools": tools,
                "stream": True, "options": self.options, "keep_alive": "30m"}
        calls: list[ToolCall] = []
        with httpx.stream("POST", f"{self.host}/api/chat", json=body, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message", {})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    calls.append(ToolCall(fn.get("name", ""), _parse_args(fn.get("arguments"))))
                if msg.get("content"):
                    yield TextDelta(msg["content"])
                if chunk.get("done"):
                    break
        if calls:
            yield ToolCalls(calls)


class OpenAICompatibleClient:
    """Any /v1/chat/completions endpoint with tool calling (Groq, OpenRouter, vLLM, OpenAI...)."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.0, timeout: float = 120):
        self.model = model or os.getenv("VOICE_AGENT_MODEL", "")
        self.base_url = (base_url or os.getenv("VOICE_AGENT_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("VOICE_AGENT_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[Event]:
        body = {"model": self.model, "messages": messages, "tools": tools, "stream": True,
                "temperature": self.temperature}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        partial: dict[int, dict] = {}
        with httpx.stream("POST", f"{self.base_url}/chat/completions", json=body,
                          headers=headers, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choice = (json.loads(data).get("choices") or [{}])[0]
                delta = choice.get("delta", {})
                if delta.get("content"):
                    yield TextDelta(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    slot = partial.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function", {})
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
        if partial:
            yield ToolCalls([ToolCall(s["name"], _parse_args(s["args"]), s["id"] or ToolCall("", {}).id)
                             for _, s in sorted(partial.items())])


class ScriptedLLM:
    """Test double: `policy(messages)` returns the events for that model turn."""

    def __init__(self, policy: Callable[[list[dict]], list[Event]]):
        self.policy = policy
        self.calls = 0

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[Event]:
        self.calls += 1
        yield from self.policy(messages)


def make_llm(provider: str | None = None) -> LLMClient:
    provider = (provider or os.getenv("VOICE_AGENT_PROVIDER", "ollama")).lower()
    if provider == "ollama":
        return OllamaClient()
    if provider in ("openai", "openai_compatible", "groq", "openrouter"):
        return OpenAICompatibleClient()
    if provider in ("rules", "baseline"):
        from .baseline import RuleBasedLLM
        return RuleBasedLLM()
    raise ValueError(f"Unknown provider '{provider}'")
