"""Dialogue manager: runs the LLM, executes its tool calls, streams the spoken reply."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Iterator

from .llm import LLMClient, TextDelta, ToolCalls
from .menu import Menu
from .order import Order
from .tools import TOOL_SCHEMAS, ToolExecutor, tool_result_text

SYSTEM_PROMPT = """You are the phone order-taker at {restaurant}, an Indian restaurant. You are talking on a
voice call, so everything you write is read aloud.

How to speak:
- Reply in the caller's style. If they speak Hinglish (Hindi in Roman letters mixed with English),
  reply in Hinglish in Roman letters, e.g. "Theek hai, do butter naan add kar diye." Otherwise English.
- Keep replies to one or two short sentences. No lists, no markdown, no emojis.
- Say prices as "rupees 240", not symbols.

Hindi numbers in Hinglish: ek=1, do=2, teen=3, char/chaar=4, paanch=5, chhe=6, saat=7, aath=8,
nau=9, das=10. "do butter naan" means TWO butter naan; "do" before an item is always the number 2.
"Do hi kar do" means "make it just two".

How to take the order:
- When the caller names items to order, call add_item immediately for EACH item in the same turn,
  with the quantity they said. Do not call search_menu first; add_item finds the item itself and
  tells you if it doesn't exist or needs a size. Use search_menu only when they ask what you have
  or what something costs.
- Never choose half or full yourself. Pass size only if the caller said it; otherwise add_item will
  tell you to ask.
- When the caller answers a size question, add ONLY that item with that size. Items already added
  are in the order; don't add them again.
- If the caller repeats an item that is already in the order ("just the gulab jamun then"), it is
  not a new item. Check the order and use set_quantity or remove_item instead of add_item.
- When the caller says delivery or pickup, call set_fulfilment in that same turn.
- When an item is unavailable and the caller picks a replacement, add the replacement.
- Never describe what you are doing ("let me check", "one moment"). Just do it, then reply.
- Use the tools for every menu lookup and every change. Never state a price, item or total
  that a tool did not give you. If an item isn't found, offer the tool's suggestions.
- Items with half/full sizes: ask which size if the caller didn't say.
- Ask whether it's delivery or pickup, and for delivery take the address.
- Once you have the items and delivery/pickup, call view_order, read back the items and the total,
  and ask "Shall I place it?". Call confirm_order only in a later turn, after the caller says yes.
  confirm_order will refuse otherwise.
- If the caller changes their mind, use remove_item or set_quantity.
- Rasmalai and any item marked unavailable cannot be ordered today; say so and suggest another dessert.
"""


@dataclass
class TurnRecord:
    user: str
    reply: str
    tool_calls: list[dict] = field(default_factory=list)
    interrupted: bool = False


class Agent:
    def __init__(self, llm: LLMClient, menu: Menu | None = None, max_tool_rounds: int = 6):
        self.llm = llm
        self.menu = menu or Menu.load()
        self.max_tool_rounds = max_tool_rounds
        self.reset()

    def reset(self) -> None:
        self.order = Order(self.menu)
        self.tools = ToolExecutor(self.menu, self.order)
        self.messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(restaurant=self.menu.restaurant)}]
        self.turns: list[TurnRecord] = []

    def greeting(self) -> str:
        text = f"Namaste, {self.menu.restaurant}. What would you like to order?"
        self.messages.append({"role": "assistant", "content": text})
        return text

    def respond(self, user_text: str, cancel: threading.Event | None = None) -> Iterator[str]:
        """Yield reply text as it streams. Stops early if `cancel` is set (caller barged in)."""
        self.messages.append({"role": "user", "content": user_text})
        self.tools.new_turn(user_text)
        record = TurnRecord(user=user_text, reply="")
        self.turns.append(record)

        for _ in range(self.max_tool_rounds + 1):
            text_parts: list[str] = []
            calls = []
            for event in self.llm.stream(self.messages, TOOL_SCHEMAS):
                if cancel is not None and cancel.is_set():
                    record.interrupted = True
                    break
                if isinstance(event, TextDelta):
                    text_parts.append(event.text)
                    record.reply += event.text
                    yield event.text
                elif isinstance(event, ToolCalls):
                    calls.extend(event.calls)

            spoken = "".join(text_parts)
            if record.interrupted:
                # Keep what was actually said so the model knows the caller cut in.
                self.messages.append({"role": "assistant", "content": spoken + " [caller interrupted]"})
                return
            if not calls:
                self.messages.append({"role": "assistant", "content": spoken})
                return

            self.messages.append({"role": "assistant", "content": spoken, "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in calls]})
            for c in calls:
                result = self.tools.call(c.name, c.arguments)
                record.tool_calls.append({"name": c.name, "arguments": c.arguments, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": c.id, "name": c.name,
                                      "content": tool_result_text(result)})

        fallback = "Sorry, I'm having trouble with that. Could you say it again?"
        record.reply += fallback
        self.messages.append({"role": "assistant", "content": fallback})
        yield fallback

    def reply_text(self, user_text: str) -> str:
        return "".join(self.respond(user_text))
