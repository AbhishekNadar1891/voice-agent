import pytest

from voice_agent.numbers import parse_quantity
from voice_agent.order import Order, OrderError
from voice_agent.tools import ToolExecutor


@pytest.mark.parametrize("query,item_id", [
    ("butter naan", "butter_naan"), ("Butter Nan", "butter_naan"), ("panir tikka", "paneer_tikka"),
    ("zeera rice", "jeera_rice"), ("murgh makhani", "butter_chicken"), ("पनीर टिक्का", "paneer_tikka"),
    ("chicken biriyani", "chicken_biryani"), ("buttermilk", "masala_chaas"), ("paneer_tikka", "paneer_tikka"),
])
def test_match_finds_item(menu, query, item_id):
    m = menu.match(query)
    assert m.ok and m.item.id == item_id


def test_ambiguous_match_asks_instead_of_guessing(menu):
    m = menu.match("chicken")
    assert not m.ok
    assert {s.id for s in m.suggestions} & {"chicken_tikka", "chicken_65", "chicken_biryani"}


def test_unknown_item(menu):
    assert not menu.match("pizza margherita").ok


def test_search_by_category(menu):
    names = {i.id for i in menu.search("desserts")}
    assert names == {"gulab_jamun", "rasmalai"}


@pytest.mark.parametrize("value,expected", [
    (2, 2), ("3", "3" and 3), ("do", 2), ("teen", 3), ("दो", 2), ("२", 2), ("a couple", 2), ("blah", None), (True, None),
])
def test_parse_quantity(value, expected):
    assert parse_quantity(value) == expected


def test_order_add_merge_and_totals(menu):
    o = Order(menu)
    o.add("butter_naan", 2)
    o.add("butter_naan", 1)
    o.add("chicken_biryani", 1, "full")
    assert len(o.lines) == 2
    assert o.subtotal == 3 * 60 + 520
    o.set_fulfilment("delivery", "12 Hill Road")
    assert o.delivery_fee == 0  # above free-delivery threshold
    assert o.total == o.subtotal


def test_delivery_fee_below_threshold(menu):
    o = Order(menu)
    o.add("masala_chaas", 1)
    o.set_fulfilment("delivery", "22 Linking Road")
    assert o.delivery_fee == menu.delivery_fee
    assert o.total == 60 + menu.delivery_fee


def test_size_defaults_and_validation(menu):
    o = Order(menu)
    assert o.add("veg_biryani").size == "half"
    with pytest.raises(OrderError):
        o.add("veg_biryani", 1, "large")
    assert o.add("butter_naan", 1, "full").size is None  # sizes ignored for items without them


def test_unavailable_and_bad_qty(menu):
    o = Order(menu)
    with pytest.raises(OrderError, match="not available"):
        o.add("rasmalai")
    with pytest.raises(OrderError):
        o.add("coke", 0)
    with pytest.raises(OrderError):
        o.add("coke", 21)


def test_remove_and_set_quantity(menu):
    o = Order(menu)
    o.add("coke", 3)
    o.remove("coke", 1)
    assert o.lines[0].qty == 2
    o.set_quantity("coke", 5)
    assert o.lines[0].qty == 5
    o.set_quantity("coke", 0)
    assert o.lines == []
    with pytest.raises(OrderError, match="not in the order"):
        o.remove("coke")


def test_confirm_needs_items_and_mode(menu):
    o = Order(menu)
    with pytest.raises(OrderError, match="at least one item"):
        o.confirm()
    o.add("coke")
    with pytest.raises(OrderError, match="delivery or pickup"):
        o.confirm()
    with pytest.raises(OrderError, match="address"):
        o.set_fulfilment("delivery")
    o.set_fulfilment("pickup")
    o.confirm()
    with pytest.raises(OrderError, match="already placed"):
        o.add("coke")


def test_tools_return_errors_not_exceptions(menu):
    ex = ToolExecutor(menu, Order(menu))
    assert ex.call("add_item", {"item": "pizza", "quantity": 1})["ok"] is False
    assert ex.call("add_item", '{"item": "coke", "quantity": "do"}')["ok"] is True
    assert ex.call("add_item", "{not json")["ok"] is False
    assert ex.call("nope", {})["ok"] is False
    assert ex.call("add_item", {"quantity": 1})["ok"] is False  # missing item
    r = ex.call("add_item", {"item": "butter chicken", "quantity": 1})
    assert r["ok"] is False and r["needs"] == "size"
    assert ex.call("add_item", {"item": "butter chicken", "quantity": 1, "size": "full"})["ok"]
    assert ex.call("view_order", {})["order"]["subtotal"] == 50 * 2 + 560
    assert ex.call("confirm_order", {})["ok"] is False  # no mode yet
    assert ex.call("set_fulfilment", {"mode": "pickup"})["ok"]
    ex.call("view_order", {})
    ex.new_turn("haan, place kar do")
    assert ex.call("confirm_order", {})["placed"] is True


def _ready(menu):
    ex = ToolExecutor(menu, Order(menu))
    ex.new_turn("two coke, pickup")
    ex.call("add_item", {"item": "coke", "quantity": 2})
    ex.call("set_fulfilment", {"mode": "pickup"})
    return ex


def test_confirm_needs_readback_in_an_earlier_turn(menu):
    ex = _ready(menu)
    ex.call("view_order", {})
    assert ex.call("confirm_order", {})["ok"] is False      # same turn as the read-back
    ex.new_turn("yes")
    assert ex.call("confirm_order", {})["placed"] is True


def test_confirm_refused_without_readback_or_after_change(menu):
    ex = _ready(menu)
    ex.new_turn("yes")
    assert "view_order" in ex.call("confirm_order", {})["error"]  # never read back
    ex.call("view_order", {})
    ex.new_turn("add a lassi")
    ex.call("add_item", {"item": "sweet lassi", "quantity": 1})
    ex.new_turn("yes")
    assert ex.call("confirm_order", {})["ok"] is False          # order changed since read-back


def test_confirm_refused_without_yes(menu):
    ex = _ready(menu)
    ex.call("view_order", {})
    for text in ("wait, one more thing", "nahi, ruko", "what is the total?"):
        ex.new_turn(text)
        assert ex.call("confirm_order", {})["ok"] is False, text
    ex.new_turn("Haan ji, place kar do.")
    assert ex.call("confirm_order", {})["placed"] is True


def test_duplicate_add_in_same_turn_ignored(menu):
    ex = ToolExecutor(menu, Order(menu))
    ex.new_turn("ek chicken tikka")
    ex.call("add_item", {"item": "chicken tikka", "quantity": 1})
    r = ex.call("add_item", {"item": "Chicken Tikka", "quantity": 1})
    assert r["duplicate"] and ex.order.lines[0].qty == 1
    ex.new_turn("one more chicken tikka")
    r = ex.call("add_item", {"item": "chicken tikka", "quantity": 1})
    assert ex.order.lines[0].qty == 2 and "already in the order" in r["warning"]


def test_size_and_qty_inside_item_name(menu):
    ex = ToolExecutor(menu, Order(menu))
    ex.new_turn("full veg biryani, half chicken biryani")
    assert ex.call("add_item", {"item": "full veg biryani", "quantity": 1})["ok"]
    assert ex.call("add_item", {"item": "Chicken Biryani (half)", "quantity": 1})["ok"]
    assert ex.call("add_item", {"item": "murgh makhani full", "quantity": 1})["ok"]
    assert ex.order.canonical() == [("butter_chicken", "full", 1), ("chicken_biryani", "half", 1),
                                    ("veg_biryani", "full", 1)]


def test_search_tool_flags_unavailable(menu):
    ex = ToolExecutor(menu, Order(menu))
    res = ex.call("search_menu", {"query": "desserts"})["results"]
    assert {r["id"]: r["available"] for r in res} == {"gulab_jamun": True, "rasmalai": False}
