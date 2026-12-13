"""Order state. All changes go through here so the LLM can never invent a price or total."""
from __future__ import annotations

from dataclasses import dataclass, field

from .menu import Menu

MAX_QTY_PER_LINE = 20
FULFILMENT_MODES = ("delivery", "pickup")


class OrderError(ValueError):
    pass


@dataclass
class OrderLine:
    item_id: str
    name: str
    qty: int
    unit_price: int
    size: str | None = None
    note: str | None = None

    @property
    def amount(self) -> int:
        return self.qty * self.unit_price

    def key(self) -> tuple:
        return (self.item_id, self.size, (self.note or "").lower())

    def label(self) -> str:
        bits = [f"{self.qty} x {self.name}"]
        if self.size:
            bits.append(f"({self.size})")
        if self.note:
            bits.append(f"[{self.note}]")
        return " ".join(bits)


@dataclass
class Order:
    menu: Menu
    lines: list[OrderLine] = field(default_factory=list)
    mode: str | None = None
    address: str | None = None
    customer_name: str | None = None
    confirmed: bool = False

    # ---- edits -------------------------------------------------------------
    def _check_open(self) -> None:
        if self.confirmed:
            raise OrderError("Order is already placed; it can't be changed on this call.")

    def _resolve_size(self, item_id: str, size: str | None) -> str | None:
        item = self.menu.get(item_id)
        if not item.sizes:
            return None
        if size is None:
            return "half"
        size = size.lower().strip()
        if size not in item.sizes:
            raise OrderError(f"{item.name} comes in {', '.join(item.sizes)}, not '{size}'.")
        return size

    def add(self, item_id: str, qty: int = 1, size: str | None = None, note: str | None = None) -> OrderLine:
        self._check_open()
        item = self.menu.get(item_id)
        if item is None:
            raise OrderError(f"Unknown item '{item_id}'.")
        if not self.menu.is_available(item_id):
            raise OrderError(f"{item.name} is not available today.")
        if not isinstance(qty, int) or qty < 1:
            raise OrderError("Quantity must be a whole number of at least 1.")
        size = self._resolve_size(item_id, size)
        note = (note or "").strip() or None
        for line in self.lines:
            if line.key() == (item_id, size, (note or "").lower()):
                if line.qty + qty > MAX_QTY_PER_LINE:
                    raise OrderError(f"Max {MAX_QTY_PER_LINE} of one item per phone order.")
                line.qty += qty
                return line
        if qty > MAX_QTY_PER_LINE:
            raise OrderError(f"Max {MAX_QTY_PER_LINE} of one item per phone order.")
        line = OrderLine(item_id, item.name, qty, item.price_for(size), size, note)
        self.lines.append(line)
        return line

    def _find(self, item_id: str, size: str | None = None) -> list[OrderLine]:
        found = [l for l in self.lines if l.item_id == item_id and (size is None or l.size == size)]
        if not found:
            name = self.menu.get(item_id).name if self.menu.get(item_id) else item_id
            raise OrderError(f"{name} is not in the order.")
        return found

    def remove(self, item_id: str, qty: int | None = None, size: str | None = None) -> None:
        """Remove `qty` units (or the whole item if qty is None)."""
        self._check_open()
        lines = self._find(item_id, size)
        if qty is None:
            for l in lines:
                self.lines.remove(l)
            return
        if qty < 1:
            raise OrderError("Quantity to remove must be at least 1.")
        remaining = qty
        for l in reversed(lines):
            take = min(l.qty, remaining)
            l.qty -= take
            remaining -= take
            if l.qty == 0:
                self.lines.remove(l)
            if remaining == 0:
                break

    def set_quantity(self, item_id: str, qty: int, size: str | None = None) -> None:
        self._check_open()
        if qty == 0:
            self.remove(item_id, None, size)
            return
        if qty < 0 or qty > MAX_QTY_PER_LINE:
            raise OrderError(f"Quantity must be between 0 and {MAX_QTY_PER_LINE}.")
        lines = self._find(item_id, size)
        first, rest = lines[0], lines[1:]
        first.qty = qty
        for l in rest:
            self.lines.remove(l)

    def set_fulfilment(self, mode: str, address: str | None = None) -> None:
        self._check_open()
        mode = mode.lower().strip()
        if mode not in FULFILMENT_MODES:
            raise OrderError("Mode must be 'delivery' or 'pickup'.")
        if mode == "delivery" and not (address and address.strip()):
            raise OrderError("Delivery needs an address.")
        self.mode = mode
        self.address = address.strip() if mode == "delivery" else None

    # ---- totals ------------------------------------------------------------
    @property
    def subtotal(self) -> int:
        return sum(l.amount for l in self.lines)

    @property
    def delivery_fee(self) -> int:
        if self.mode != "delivery" or self.subtotal >= self.menu.free_delivery_above:
            return 0
        return self.menu.delivery_fee

    @property
    def total(self) -> int:
        return self.subtotal + self.delivery_fee

    def missing_for_confirmation(self) -> list[str]:
        missing = []
        if not self.lines:
            missing.append("at least one item")
        if self.mode is None:
            missing.append("delivery or pickup")
        return missing

    def confirm(self) -> None:
        self._check_open()
        missing = self.missing_for_confirmation()
        if missing:
            raise OrderError("Can't place the order yet; still need: " + ", ".join(missing) + ".")
        self.confirmed = True

    def summary(self) -> dict:
        return {
            "lines": [{"item": l.item_id, "name": l.name, "qty": l.qty, "size": l.size,
                       "note": l.note, "amount": l.amount} for l in self.lines],
            "subtotal": self.subtotal,
            "delivery_fee": self.delivery_fee,
            "total": self.total,
            "mode": self.mode,
            "address": self.address,
            "confirmed": self.confirmed,
        }

    def canonical(self) -> list[tuple]:
        """Order contents in a comparable form (used by the evals)."""
        return sorted((l.item_id, l.size, l.qty) for l in self.lines)
