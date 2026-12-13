"""Menu loading and fuzzy item matching (English, romanised Hinglish and Devanagari)."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

DEFAULT_MENU = Path(__file__).parent / "data" / "menu.json"

# Score (0-100) a fuzzy match needs before we treat it as the item the caller meant.
MATCH_THRESHOLD = 82
# Below this the match is ambiguous enough that the agent should ask instead of guessing.
SUGGEST_THRESHOLD = 60


def normalise(text: str) -> str:
    """Lower-case, strip punctuation and accents; keeps Devanagari letters and digits."""
    text = unicodedata.normalize("NFKC", text).lower()
    # Drop punctuation and symbols but keep letters, digits and combining marks: Devanagari vowel
    # signs (e.g. the 'o' in दो) are marks, and a plain \w regex would strip them.
    text = "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class MenuItem:
    id: str
    name: str
    category: str
    veg: bool
    price: int
    sizes: dict[str, int] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)

    def price_for(self, size: str | None) -> int:
        if self.sizes:
            return self.sizes[size or "half"]
        return self.price

    def describe(self) -> dict:
        d = {"id": self.id, "name": self.name, "category": self.category,
             "veg": self.veg, "price": self.price}
        if self.sizes:
            d["sizes"] = self.sizes
        return d


@dataclass
class Match:
    item: MenuItem | None
    score: float
    suggestions: list[MenuItem]

    @property
    def ok(self) -> bool:
        return self.item is not None


class Menu:
    def __init__(self, data: dict):
        self.restaurant: str = data["restaurant"]
        self.delivery_fee: int = data.get("delivery_fee", 0)
        self.free_delivery_above: int = data.get("free_delivery_above", 10**9)
        self.unavailable: set[str] = set(data.get("unavailable_today", []))
        self.items: dict[str, MenuItem] = {}
        for raw in data["items"]:
            item = MenuItem(**raw)
            self.items[item.id] = item
        # alias -> item id, used for fuzzy search
        self._alias_index: dict[str, str] = {}
        for item in self.items.values():
            for alias in [item.name, item.id.replace("_", " "), *item.aliases]:
                self._alias_index[normalise(alias)] = item.id

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MENU) -> "Menu":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get(self, item_id: str) -> MenuItem | None:
        return self.items.get(item_id)

    def is_available(self, item_id: str) -> bool:
        return item_id not in self.unavailable

    def match(self, query: str) -> Match:
        """Find the item a caller means. Exact alias or id first, then fuzzy."""
        q = normalise(query)
        if not q:
            return Match(None, 0.0, [])
        if q in self.items:
            return Match(self.items[q], 100.0, [])
        if q in self._alias_index:
            return Match(self.items[self._alias_index[q]], 100.0, [])

        # A word that belongs to several dishes ("chicken", "biryani") is ambiguous: ask, don't guess.
        q_words = set(q.split())
        containing = {iid for alias, iid in self._alias_index.items() if q_words <= set(alias.split())}
        if len(containing) > 1:
            return Match(None, 0.0, [self.items[i] for i in sorted(containing)][:4])

        results = process.extract(q, list(self._alias_index), scorer=fuzz.WRatio, limit=8)
        seen: list[str] = []
        scored: list[tuple[str, float]] = []
        for alias, score, _ in results:
            item_id = self._alias_index[alias]
            if item_id not in seen:
                seen.append(item_id)
                scored.append((item_id, score))
        if not scored:
            return Match(None, 0.0, [])
        best_id, best_score = scored[0]
        runner_up = scored[1][1] if len(scored) > 1 else 0.0
        # Accept only a clear winner: "chicken" alone should not silently become Chicken Tikka.
        if best_score >= MATCH_THRESHOLD and best_score - runner_up >= 4:
            return Match(self.items[best_id], best_score, [])
        suggestions = [self.items[i] for i, s in scored if s >= SUGGEST_THRESHOLD][:3]
        return Match(None, best_score, suggestions)

    def search(self, query: str, limit: int = 5) -> list[MenuItem]:
        """Loose search for browsing ('what veg starters do you have?')."""
        q = normalise(query)
        hits: list[MenuItem] = []
        for item in self.items.values():
            if q in (item.category, "veg" if item.veg else "non veg"):
                hits.append(item)
        if hits:
            return hits[:limit]
        m = self.match(query)
        if m.ok:
            return [m.item]
        if m.suggestions:
            return m.suggestions
        words = set(q.split())
        return [i for i in self.items.values()
                if words & set(normalise(" ".join([i.name, *i.aliases])).split())][:limit]
