import contextlib
import json
import threading

from voice_agent import llm as llm_mod
from voice_agent.agent import Agent
from voice_agent.baseline import RuleBasedLLM
from voice_agent.llm import OllamaClient, OpenAICompatibleClient, ScriptedLLM, TextDelta, ToolCall, ToolCalls


def test_agent_runs_tool_loop_and_records(menu):
    def policy(messages):
        if messages[-1]["role"] == "user":
            return [TextDelta("One sec. "), ToolCalls([ToolCall("add_item", {"item": "garlic naan", "quantity": 2})])]
        result = json.loads(messages[-1]["content"])
        return [TextDelta(f"Added, subtotal rupees {result['subtotal']}.")]

    agent = Agent(ScriptedLLM(policy), menu)
    agent.greeting()
    reply = agent.reply_text("two garlic naan")
    assert reply == "One sec. Added, subtotal rupees 140."
    assert agent.order.subtotal == 140
    assert agent.turns[-1].tool_calls[0]["name"] == "add_item"
    roles = [m["role"] for m in agent.messages]
    assert roles == ["system", "assistant", "user", "assistant", "tool", "assistant"]


def test_agent_gives_up_after_max_tool_rounds(menu):
    agent = Agent(ScriptedLLM(lambda m: [ToolCalls([ToolCall("view_order", {})])]), menu, max_tool_rounds=2)
    assert "trouble" in agent.reply_text("hello")
    assert len(agent.turns[-1].tool_calls) == 3


def test_agent_stops_on_cancel(menu):
    cancel = threading.Event()

    def policy(messages):
        cancel.set()  # caller barges in while the model is talking
        return [TextDelta("Sure, "), TextDelta("anything else?")]

    agent = Agent(ScriptedLLM(policy), menu)
    out = list(agent.respond("hi", cancel=cancel))
    assert out == []
    assert agent.turns[-1].interrupted
    assert agent.messages[-1]["content"].endswith("[caller interrupted]")


def test_rule_baseline_full_call(menu):
    agent = Agent(RuleBasedLLM(menu), menu)
    agent.greeting()
    agent.reply_text("Do butter naan aur ek chicken biryani")
    assert "half or full" in agent.turns[-1].reply
    agent.reply_text("full")
    agent.reply_text("make it 3 butter naan")
    reply = agent.reply_text("pickup")
    assert "Shall I place it" in reply
    agent.reply_text("haan")
    assert agent.order.confirmed
    assert agent.order.canonical() == [("butter_naan", None, 3), ("chicken_biryani", "full", 1)]


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield from self.lines


def fake_stream(lines, capture):
    @contextlib.contextmanager
    def _stream(method, url, json=None, headers=None, timeout=None):
        capture.update(url=url, body=json)
        yield FakeResponse(lines)
    return _stream


def test_ollama_client_streams_text_and_tools(monkeypatch):
    lines = [json.dumps({"message": {"content": "Theek "}, "done": False}),
             json.dumps({"message": {"content": "hai.", "tool_calls": [
                 {"function": {"name": "add_item", "arguments": {"item": "coke", "quantity": 1}}}]}, "done": False}),
             json.dumps({"message": {"content": ""}, "done": True})]
    cap = {}
    monkeypatch.setattr(llm_mod.httpx, "stream", fake_stream(lines, cap))
    msgs = [{"role": "user", "content": "ek coke"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "view_order", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "view_order", "content": "{}"}]
    events = list(OllamaClient(model="m", host="http://x").stream(msgs, []))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Theek ", "hai."]
    assert events[-1].calls[0].name == "add_item" and events[-1].calls[0].arguments["quantity"] == 1
    assert cap["body"]["messages"][1]["tool_calls"][0]["function"]["arguments"] == {}
    assert cap["body"]["messages"][2]["tool_name"] == "view_order"


def test_openai_client_assembles_partial_tool_calls(monkeypatch):
    chunks = [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "add_", "arguments": '{"item": "co'}}]}}]},
              {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "item", "arguments": 'ke", "quantity": 2}'}}]}}]},
              {"choices": [{"delta": {"content": "Done."}}]}]
    lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
    monkeypatch.setattr(llm_mod.httpx, "stream", fake_stream(lines, {}))
    events = list(OpenAICompatibleClient(model="m", base_url="http://x").stream([], []))
    assert events[0].text == "Done."
    call = events[1].calls[0]
    assert (call.name, call.arguments, call.id) == ("add_item", {"item": "coke", "quantity": 2}, "a")
