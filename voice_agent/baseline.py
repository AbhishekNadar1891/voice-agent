"""Rule-based stand-in for the LLM: keyword parsing into the same tool calls.

Two uses: the app and tests run with no model at all, and the task eval has a floor to beat.
It handles the common phrasings in English and romanised Hinglish and nothing clever beyond that.
"""
from __future__ import annotations

import json
import re
from typing import Iterator

from .llm import Event, TextDelta, ToolCall, ToolCalls
from .menu import Menu, normalise
from .numbers import _WORDS

YES = {"yes", "yeah", "yep", "haan", "ha", "han", "ji", "haan ji", "confirm", "place it", "theek hai",
       "thik hai", "ok", "okay", "sure", "done", "kar do", "place kar do", "हाँ", "हां"}
PICKUP = ("pickup", "pick up", "takeaway", "take away", "le jaunga", "le jaungi", "lene aaunga",
          "lene aaungi", "collect")
DELIVERY = ("deliver", "delivery", "bhej do", "bhejna", "address")
REMOVE = ("remove", "cancel", "hata do", "hatao", "nahi chahiye", "don't want", "dont want", "no more",
          "mat dalo", "nikal do")
SET_QTY = ("make it", "make that", "kar do", "change to", "instead")
CLAUSE_SPLIT = re.compile(r"\b(?:and|aur|plus|also|bhi|then|phir)\b|,")


class RuleBasedLLM:
    def __init__(self, menu: Menu | None = None):
        self.menu = menu or Menu.load()
        aliases = []
        for item in self.menu.items.values():
            for a in {item.name, *item.aliases}:
                aliases.append((normalise(a), item.id))
        self._aliases = sorted(aliases, key=lambda x: -len(x[0]))

    # ---- parsing ---------------------------------------------------------------
    def _find_items(self, clause: str) -> list[tuple[str, int | None, str | None]]:
        found, taken = [], clause
        for alias, item_id in self._aliases:
            m = re.search(rf"(?:^|\s){re.escape(alias)}s?(?:\s|$)", taken)
            if not m:
                continue
            before = taken[:m.start()].split()[-3:]
            qty = None
            for w in reversed(before):
                if w.isdigit() or w in _WORDS:
                    qty = int(w) if w.isdigit() else _WORDS[w]
                    break
            window = " ".join(before) + " " + taken[m.end():m.end() + 12]
            size = "full" if re.search(r"\bfull\b", window) else "half" if re.search(r"\bhalf\b", window) else None
            found.append((item_id, qty, size))
            taken = taken[:m.start()] + " " + "_" * len(alias) + " " + taken[m.end():]
        return found

    @staticmethod
    def _address(text: str) -> str | None:
        m = re.search(r"(?:address is|address|deliver(?:y)? to|delivery chahiye|delivery|bhej do|to)\s+(.+)", text)
        if m:
            addr = m.group(1).strip(" .")
            return addr if len(addr) > 3 else None
        return None

    def _pending_size(self, messages: list[dict]) -> dict | None:
        """If our last tool result asked for a size, return that add_item's arguments."""
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m["role"] == "user" and i != len(messages) - 1:
                return None
            if m["role"] == "tool":
                res = json.loads(m["content"])
                if res.get("needs") == "size":
                    for j in range(i - 1, -1, -1):
                        a = messages[j]
                        if a["role"] == "assistant" and a.get("tool_calls"):
                            for c in a["tool_calls"]:
                                if c["id"] == m.get("tool_call_id"):
                                    return json.loads(c["function"]["arguments"])
                    return None
        return None

    def _plan(self, messages: list[dict]) -> list[ToolCall]:
        text = normalise(messages[-1]["content"])
        last_bot = next((m.get("content") or "" for m in reversed(messages[:-1])
                         if m["role"] == "assistant" and m.get("content")), "")
        calls: list[ToolCall] = []

        pending = self._pending_size(messages)
        size_word = re.search(r"\b(half|full)\b", text)
        if pending and size_word and not self._find_items(text):
            return [ToolCall("add_item", {**pending, "size": size_word.group(1)})]

        if "place it" in last_bot.lower() and (text in YES or any(text.startswith(y + " ") for y in YES)):
            return [ToolCall("confirm_order", {})]

        if any(k in text for k in PICKUP):
            calls.append(ToolCall("set_fulfilment", {"mode": "pickup"}))
        elif any(k in text for k in DELIVERY):
            addr = self._address(text)
            if addr:
                calls.append(ToolCall("set_fulfilment", {"mode": "delivery", "address": addr}))

        for clause in CLAUSE_SPLIT.split(text):
            clause = clause.strip()
            if not clause:
                continue
            items = self._find_items(clause)
            if not items:
                continue
            if any(k in clause for k in REMOVE):
                for item_id, qty, _ in items:
                    args = {"item": item_id}
                    if qty:
                        args["quantity"] = qty
                    calls.append(ToolCall("remove_item", args))
            elif any(k in clause for k in SET_QTY) and len(items) == 1 and items[0][1] is not None:
                calls.append(ToolCall("set_quantity", {"item": items[0][0], "quantity": items[0][1]}))
            else:
                for item_id, qty, size in items:
                    args = {"item": item_id, "quantity": qty or 1}
                    if size:
                        args["size"] = size
                    calls.append(ToolCall("add_item", args))

        if calls and (any(c.name == "set_fulfilment" for c in calls) or self._has_mode(messages)):
            calls.append(ToolCall("view_order", {}))
        return calls

    @staticmethod
    def _has_mode(messages: list[dict]) -> bool:
        return any(m["role"] == "tool" and m.get("name") == "set_fulfilment"
                   and json.loads(m["content"]).get("ok") for m in messages)

    # ---- speaking ----------------------------------------------------------------
    @staticmethod
    def _speak(results: list[dict]) -> str:
        parts = []
        ask_place = False
        for r in results:
            if r.get("placed"):
                return f"Your order is placed. Total rupees {r['total']}, about {r['eta_minutes']} minutes."
            if r.get("needs") == "size":
                parts.append(r["error"].replace("Ask the caller: ", ""))
            elif not r.get("ok"):
                dym = r.get("did_you_mean")
                parts.append(r["error"] + (f" Did you mean {', '.join(dym)}?" if dym else ""))
            elif "added" in r:
                parts.append(f"Added {r['added']}.")
            elif "order" in r:
                o = r["order"]
                if o["mode"]:
                    items = ", ".join(f"{l['qty']} {l['name']}" for l in o["lines"]) or "nothing yet"
                    parts.append(f"You have {items}, total rupees {o['total']}. Shall I place it?")
                    ask_place = True
                else:
                    parts.append("Updated.")
            elif "mode" in r:
                parts.append(f"{r['mode'].capitalize()} noted.")
            elif "results" in r:
                parts.append("We have " + ", ".join(f"{i['name']} at rupees {i['price']}" for i in r["results"]) + ".")
        if not ask_place:
            parts.append("Anything else? Delivery or pickup?")
        return " ".join(parts)

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[Event]:
        last = messages[-1]
        if last["role"] == "tool":
            results = []
            for m in reversed(messages):
                if m["role"] != "tool":
                    break
                results.insert(0, json.loads(m["content"]))
            yield TextDelta(self._speak(results))
            return
        calls = self._plan(messages)
        if calls:
            yield ToolCalls(calls)
        else:
            yield TextDelta("Sorry, which item would you like?")
