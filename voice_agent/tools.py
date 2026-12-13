"""Tools the LLM calls to read the menu and change the order.

The LLM decides *what* the caller wants; these functions decide whether it's valid and what it
costs. Every result is a small JSON-able dict the LLM can read back to the caller.
"""
from __future__ import annotations

import json
from typing import Any, Callable

import re

from .menu import Menu, normalise
from .numbers import _WORDS, parse_quantity
from .order import Order, OrderError

TOOL_SCHEMAS: list[dict] = [
    {"type": "function", "function": {
        "name": "search_menu",
        "description": "Look up menu items, prices and sizes. Use for questions like 'what veg starters "
                       "do you have' or 'how much is biryani'. Never quote a price without calling this.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Item name, category (starters, mains, rice, "
                      "breads, desserts, drinks) or 'veg' / 'non veg'."}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "add_item",
        "description": "Add an item to the order.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string", "description": "Item name as the caller said it."},
            "quantity": {"type": "integer", "minimum": 1},
            "size": {"type": "string", "enum": ["half", "full"],
                     "description": "Only for items that come in half/full."},
            "note": {"type": "string", "description": "e.g. 'less spicy', 'no onion'."}},
            "required": ["item", "quantity"]}}},
    {"type": "function", "function": {
        "name": "remove_item",
        "description": "Remove an item, or some units of it, from the order.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string"},
            "quantity": {"type": "integer", "minimum": 1,
                         "description": "How many to remove. Omit to remove the item completely."}},
            "required": ["item"]}}},
    {"type": "function", "function": {
        "name": "set_quantity",
        "description": "Change how many of an item are in the order ('make it three naans').",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string"},
            "quantity": {"type": "integer", "minimum": 0}},
            "required": ["item", "quantity"]}}},
    {"type": "function", "function": {
        "name": "view_order",
        "description": "Get the current order with subtotal, delivery fee and total.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "set_fulfilment",
        "description": "Record delivery or pickup. Delivery needs the address.",
        "parameters": {"type": "object", "properties": {
            "mode": {"type": "string", "enum": ["delivery", "pickup"]},
            "address": {"type": "string"}},
            "required": ["mode"]}}},
    {"type": "function", "function": {
        "name": "confirm_order",
        "description": "Place the order. Only call after reading the full order and total back to the "
                       "caller and hearing them say yes.",
        "parameters": {"type": "object", "properties": {}}}},
]


YES_WORDS = ("yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "place it", "go ahead", "correct",
             "haan", "han", "ha", "ji", "haanji", "theek hai", "thik hai", "kar do", "place kar", "हाँ", "हां", "जी")
NO_WORDS = ("no", "not", "nahi", "nahin", "wait", "ruko", "ruk", "hold on", "change", "nako", "मत", "नहीं")


def is_affirmative(text: str) -> bool:
    words = f" {normalise(text)} "
    if any(f" {w} " in words for w in NO_WORDS):
        return False
    return any(f" {w} " in words for w in YES_WORDS)


class ToolExecutor:
    """Executes tool calls. Rules that must never be left to the model live here:

    - confirm_order only works if the order was read back in an earlier turn, hasn't changed since,
      and the caller's latest words are a yes.
    - the same add_item repeated within one turn is ignored (small models re-issue calls).
    """

    def __init__(self, menu: Menu, order: Order):
        self.menu = menu
        self.order = order
        self.turn = 0
        self.user_text = ""
        self._readback: tuple[int, str] | None = None  # (turn, order snapshot) of the last view_order
        self._added_this_turn: set[tuple] = set()
        self._fns: dict[str, Callable[..., dict]] = {
            "search_menu": self.search_menu,
            "add_item": self.add_item,
            "remove_item": self.remove_item,
            "set_quantity": self.set_quantity,
            "view_order": self.view_order,
            "set_fulfilment": self.set_fulfilment,
            "confirm_order": self.confirm_order,
        }

    def new_turn(self, user_text: str) -> None:
        self.turn += 1
        self.user_text = user_text
        self._added_this_turn.clear()

    def _snapshot(self) -> str:
        o = self.order.summary()
        return json.dumps([o["lines"], o["mode"], o["address"], o["total"]], sort_keys=True)

    def call(self, name: str, arguments: dict | str | None) -> dict:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return {"ok": False, "error": "Arguments were not valid JSON."}
        arguments = arguments or {}
        fn = self._fns.get(name)
        if fn is None:
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        try:
            return fn(**arguments)
        except OrderError as e:
            return {"ok": False, "error": str(e)}
        except TypeError as e:  # wrong / missing arguments from the model
            return {"ok": False, "error": f"Bad arguments for {name}: {e}"}

    # ---- helpers -------------------------------------------------------------
    @staticmethod
    def _split_item_text(item: str) -> tuple[str, str | None, int | None]:
        """'full veg biryani' -> ('veg biryani', 'full', None); '2 butter naan' -> ('butter naan', None, 2)."""
        words = normalise(item).split()
        size = qty = None
        kept = []
        for i, w in enumerate(words):
            if w in ("half", "full"):
                size = w
            elif w in ("wala", "wali", "plate", "plates", "portion"):
                continue
            elif i == 0 and (w.isdigit() or (w in _WORDS and w not in ("a", "an"))):
                qty = int(w) if w.isdigit() else _WORDS[w]
            else:
                kept.append(w)
        return " ".join(kept) or item, size, qty

    def _resolve(self, item: str) -> tuple[str | None, dict | None]:
        m = self.menu.match(item)
        if not m.ok:
            stripped, _, _ = self._split_item_text(item)
            if stripped != item:
                m = self.menu.match(stripped)
        if m.ok:
            return m.item.id, None
        return None, {"ok": False, "error": f"Couldn't find '{item}' on the menu.",
                      "did_you_mean": [s.name for s in m.suggestions]}

    @staticmethod
    def _qty(value, default: int | None = 1) -> int | None:
        if value is None:
            return default
        q = parse_quantity(value)
        if q is None:
            raise OrderError(f"Couldn't read quantity '{value}'.")
        return q

    # ---- tools ---------------------------------------------------------------
    def search_menu(self, query: str) -> dict:
        items = self.menu.search(query)
        return {"ok": True, "results": [
            {**i.describe(), "available": self.menu.is_available(i.id)} for i in items]}

    def add_item(self, item: str, quantity=1, size: str | None = None, note: str | None = None) -> dict:
        _, size_in_name, _ = self._split_item_text(item)
        size = size or size_in_name
        item_id, err = self._resolve(item)
        if err:
            return err
        menu_item = self.menu.get(item_id)
        if menu_item.sizes and size is None:
            return {"ok": False, "needs": "size",
                    "error": f"Ask the caller: {menu_item.name} half or full?",
                    "sizes": menu_item.sizes}
        qty = self._qty(quantity)
        key = (item_id, qty, (size or "").lower() if menu_item.sizes else None, (note or "").strip().lower())
        if key in self._added_this_turn:
            return {"ok": True, "duplicate": True,
                    "note": f"Already added {menu_item.name} in this turn; not added again.",
                    "current_lines": self.order.summary()["lines"]}
        already = [l for l in self.order.lines if l.item_id == item_id]
        line = self.order.add(item_id, qty, size, note)
        self._added_this_turn.add(key)
        result = {"ok": True, "added": f"{qty} x {menu_item.name}" + (f" ({line.size})" if line.size else ""),
                  "now_in_order": line.label(), "subtotal": self.order.subtotal}
        if already:
            result["warning"] = (f"{menu_item.name} was already in the order, so the quantity went up. If the "
                                 "caller only repeated it, use set_quantity to put it back.")
        return result

    def remove_item(self, item: str, quantity=None) -> dict:
        item_id, err = self._resolve(item)
        if err:
            return err
        self.order.remove(item_id, self._qty(quantity, default=None))
        return {"ok": True, "order": self.order.summary()}

    def set_quantity(self, item: str, quantity) -> dict:
        item_id, err = self._resolve(item)
        if err:
            return err
        self.order.set_quantity(item_id, self._qty(quantity))
        return {"ok": True, "order": self.order.summary()}

    def view_order(self) -> dict:
        self._readback = (self.turn, self._snapshot())
        return {"ok": True, "order": self.order.summary(),
                "next": "Read the items and total to the caller and ask if you should place it."}

    def set_fulfilment(self, mode: str, address: str | None = None) -> dict:
        self.order.set_fulfilment(mode, address)
        return {"ok": True, "mode": self.order.mode, "address": self.order.address,
                "delivery_fee": self.order.delivery_fee, "total": self.order.total}

    def confirm_order(self) -> dict:
        if self.order.missing_for_confirmation():
            self.order.confirm()  # raises with the list of what's missing
        if self._readback is None or self._readback[0] >= self.turn or self._readback[1] != self._snapshot():
            return {"ok": False, "error": "Not placed. First call view_order, read the items and total to the "
                    "caller, and ask them to confirm. Place it on their next yes."}
        if not is_affirmative(self.user_text):
            return {"ok": False, "error": "Not placed: the caller hasn't said yes to the read-back."}
        self.order.confirm()
        return {"ok": True, "placed": True, "total": self.order.total,
                "eta_minutes": 35 if self.order.mode == "delivery" else 20}


def tool_result_text(result: Any) -> str:
    return json.dumps(result, ensure_ascii=False)
