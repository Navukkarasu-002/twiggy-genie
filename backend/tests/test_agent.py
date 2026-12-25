"""Pure unit tests for twiggy.agent rule planner (no PostgreSQL required)."""
import asyncio
from types import SimpleNamespace

from twiggy import agent


class FakeMCPSession:
    def __init__(self, restaurants, initial_cart=None):
        self.restaurants = restaurants
        self.cart = initial_cart or {"items": [], "total": 0}
        self.calls = []

    async def call_tool(self, tool, args):
        self.calls.append((tool, args))
        if tool == "view_cart":
            return SimpleNamespace(isError=False, structuredContent=self.cart, content=[])
        if tool == "search_restaurants":
            words = (args.get("dish") or "").lower().split()
            out = []
            for r in self.restaurants:
                matched = []
                for d in r["dishes"]:
                    if args.get("max_price") is not None and d["price"] > args["max_price"]:
                        continue
                    hits = sum(w in d["name"].lower() for w in words)
                    if words and not hits:
                        continue
                    matched.append((hits, d))
                if matched:
                    matched.sort(key=lambda x: x[0], reverse=True)
                    out.append({**r, "dishes": [d for _, d in matched]})
            return SimpleNamespace(isError=False, structuredContent=out, content=[])
        if tool == "add_to_cart":
            did = args["dish_id"]
            qty = args["quantity"]
            set_qty = args.get("set_quantity", False)
            if qty == 0 and set_qty:
                self.cart["items"] = [i for i in self.cart["items"] if i["dish_id"] != did]
            else:
                dish_map = {d["id"]: (r, d) for r in self.restaurants for d in r["dishes"]}
                r, d = dish_map[did]
                existing = next((i for i in self.cart["items"] if i["dish_id"] == did), None)
                new_qty = qty if set_qty or not existing else existing["quantity"] + qty
                item = {
                    "dish_id": did,
                    "name": d["name"],
                    "restaurant": r["name"],
                    "quantity": new_qty,
                    "price": d["price"],
                    "line_total": d["price"] * new_qty,
                    "allergens": d.get("allergens", []),
                    "veg_type": d.get("veg_type", "veg"),
                    "jain_friendly": d.get("jain_friendly", False),
                }
                if existing:
                    existing.update(item)
                else:
                    self.cart["items"].append(item)
            self.cart["total"] = sum(i["line_total"] for i in self.cart["items"])
            return SimpleNamespace(isError=False, structuredContent=self.cart, content=[])
        raise AssertionError(f"Unexpected tool call: {tool}")


def _catalog():
    return [
        {
            "id": "R1",
            "name": "Spice Hub",
            "cuisine": "North Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D1", "name": "Kadai Paneer", "veg_type": "veg", "jain_friendly": True, "allergens": ["dairy"], "price": 220, "spice_level": 3, "eta_minutes": 25},
                {"id": "D2", "name": "Paneer Biryani", "veg_type": "veg", "jain_friendly": False, "allergens": ["dairy"], "price": 320, "spice_level": 3, "eta_minutes": 30},
                {"id": "D3", "name": "Veg Dum Biryani", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 250, "spice_level": 2, "eta_minutes": 25},
                {"id": "D4", "name": "Gulab Jamun", "veg_type": "veg", "jain_friendly": True, "allergens": ["dairy"], "price": 120, "spice_level": 0, "eta_minutes": 20},
                {"id": "D5", "name": "Egg Fried Rice", "veg_type": "egg", "jain_friendly": False, "allergens": ["egg"], "price": 180, "spice_level": 2, "eta_minutes": 22},
            ],
        }
    ]


def test_paneer_biryani_never_substitutes_kadai_paneer():
    # Budget 250 excludes Paneer Biryani (320), leaving Kadai Paneer (220) as a partial hit.
    s = FakeMCPSession(_catalog())
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "order paneer biryani under 250", set(), "veg"))
    assert s.cart["items"] == []
    assert "unavailable" in reply.lower()
    assert "Kadai Paneer" in reply
    assert "alternative" in reply.lower()


def test_exact_plural_paneer_biryanis_adds_paneer_biryani():
    s = FakeMCPSession(_catalog())
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "order 2 paneer biryanis", set(), "veg"))
    assert reply == ""
    assert len(s.cart["items"]) == 1
    assert s.cart["items"][0]["name"] == "Paneer Biryani"
    assert s.cart["items"][0]["quantity"] == 2


def test_allergen_blocked_dish_refuses_without_silent_substitution():
    s = FakeMCPSession(_catalog())
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "paneer biryani", {"dairy"}, "veg"))
    assert s.cart["items"] == []
    assert "unavailable" in reply.lower()


def test_dessert_category_still_adds_a_safe_dessert():
    s = FakeMCPSession(_catalog())
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "a dessert under 150", set(), "veg"))
    assert reply == ""
    assert len(s.cart["items"]) == 1
    assert s.cart["items"][0]["name"] == "Gulab Jamun"


def test_swap_generic_picks_different_dish_and_keeps_quantity():
    initial_cart = {
        "items": [
            {
                "dish_id": "D1",
                "name": "Kadai Paneer",
                "restaurant": "Spice Hub",
                "quantity": 3,
                "price": 220,
                "line_total": 660,
                "allergens": ["dairy"],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 660,
    }
    s = FakeMCPSession(_catalog(), initial_cart=initial_cart)
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "swap it for something else", set(), "veg"))
    assert reply == ""
    assert len(s.cart["items"]) == 1
    assert s.cart["items"][0]["dish_id"] != "D1"
    assert s.cart["items"][0]["quantity"] == 3


def test_swap_named_dish_keeps_quantity_and_never_silently_substitutes():
    initial_cart = {
        "items": [
            {
                "dish_id": "D3",
                "name": "Veg Dum Biryani",
                "restaurant": "Spice Hub",
                "quantity": 2,
                "price": 250,
                "line_total": 500,
                "allergens": [],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 500,
    }
    s = FakeMCPSession(_catalog(), initial_cart=initial_cart)
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "swap it for paneer biryani under 400", set(), "veg"))
    # Total budget 400 // qty 2 = max_price 200 -> no Paneer Biryani (320) fits, cart stays intact
    assert s.cart["items"][0]["dish_id"] == "D3"
    assert s.cart["items"][0]["quantity"] == 2
    assert "unavailable" in reply.lower()

    # Now swap to an affordable exact match -> different dish, qty preserved
    reply2 = asyncio.run(agent.rules(s, trace, "swap it for paneer biryani", set(), "veg"))
    assert reply2 == ""
    assert s.cart["items"][0]["dish_id"] == "D2"
    assert s.cart["items"][0]["quantity"] == 2


def test_swap_on_empty_cart_asks_what_to_order():
    s = FakeMCPSession(_catalog())
    reply = asyncio.run(agent.rules(s, [], "swap it", set(), "veg"))
    assert "empty" in reply.lower()
    assert s.cart["items"] == []


def test_swap_when_only_same_dish_exists_keeps_cart():
    only_one = [{"id": "R1", "name": "Solo", "cuisine": "Veg", "rating": 4.0, "dishes": [_catalog()[0]["dishes"][0]]}]
    initial_cart = {
        "items": [
            {
                "dish_id": "D1",
                "name": "Kadai Paneer",
                "restaurant": "Solo",
                "quantity": 4,
                "price": 220,
                "line_total": 880,
                "allergens": ["dairy"],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 880,
    }
    s = FakeMCPSession(only_one, initial_cart=initial_cart)
    reply = asyncio.run(agent.rules(s, [], "swap it", set(), "veg"))
    assert "different" in reply.lower()
    assert s.cart["items"][0]["dish_id"] == "D1"
    assert s.cart["items"][0]["quantity"] == 4


def test_negated_dish_word_is_not_treated_as_requested_dish():
    s = FakeMCPSession(_catalog())
    trace = []
    reply = asyncio.run(agent.rules(s, trace, "paneer biryani, no egg", set(), "veg"))
    assert reply == ""
    assert s.cart["items"][0]["name"] == "Paneer Biryani"


def test_swap_explicit_digit_quantity_updates_quantity():
    initial_cart = {
        "items": [
            {
                "dish_id": "D1",
                "name": "Kadai Paneer",
                "restaurant": "Spice Hub",
                "quantity": 1,
                "price": 220,
                "line_total": 220,
                "allergens": ["dairy"],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 220,
    }
    s = FakeMCPSession(_catalog(), initial_cart=initial_cart)
    reply = asyncio.run(agent.rules(s, [], "swap for 2 paneer biryanis", set(), "veg"))
    assert reply == ""
    assert s.cart["items"][0]["dish_id"] == "D2"
    assert s.cart["items"][0]["quantity"] == 2


def test_add_to_cart_error_is_returned_not_swallowed():
    class ErrorCartSession(FakeMCPSession):
        async def call_tool(self, tool, args):
            if tool == "add_to_cart":
                from types import SimpleNamespace
                return SimpleNamespace(isError=True, structuredContent=None, content=[SimpleNamespace(text="quantity must be 1 to 50")])
            return await super().call_tool(tool, args)

    s = ErrorCartSession(_catalog())
    reply = asyncio.run(agent.rules(s, [], "order 99 paneer biryanis", set(), "veg"))
    assert "quantity must be 1 to 50" in reply


def test_is_near_identical_variants():
    assert agent._is_near_identical("Mysore Masala Dosa", "Masala Dosa") is True
    assert agent._is_near_identical("Masala Dosa", "Mysore Masala Dosa (Special)") is True
    assert agent._is_near_identical("Paneer Biryani", "Paneer Biryani (Large)") is True
    assert agent._is_near_identical("Chicken Biryani", "Hyderabadi Chicken Biryani") is True
    assert agent._is_near_identical("Mysore Masala Dosa", "Idli Sambar") is False
    assert agent._is_near_identical("Kadai Paneer", "Paneer Biryani") is False


def test_swap_keeps_earlier_price_eta_diet_and_allergens():
    catalog = [
        {
            "id": "R1",
            "name": "South Cafe",
            "cuisine": "South Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D1", "name": "Idli Sambar", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 180, "spice_level": 1, "eta_minutes": 20},
                # Violates price (350 > 300)
                {"id": "D2", "name": "Veg Thali", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 350, "spice_level": 2, "eta_minutes": 20},
                # Violates ETA (45 > 30)
                {"id": "D3", "name": "Rava Upma", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 160, "spice_level": 1, "eta_minutes": 45},
                # Violates allergen (peanut)
                {"id": "D4", "name": "Peanut Chikki", "veg_type": "veg", "jain_friendly": True, "allergens": ["peanut"], "price": 120, "spice_level": 0, "eta_minutes": 15},
                # Violates diet (nonveg)
                {"id": "D5", "name": "Chicken Kathi Roll", "veg_type": "nonveg", "jain_friendly": False, "allergens": [], "price": 200, "spice_level": 3, "eta_minutes": 20},
            ],
        }
    ]
    initial_cart = {
        "items": [
            {
                "dish_id": "D1",
                "name": "Idli Sambar",
                "restaurant": "South Cafe",
                "quantity": 1,
                "price": 180,
                "line_total": 180,
                "allergens": [],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 180,
    }
    history = [
        {"role": "user", "content": "veg dish under 300 in 30 minutes, no peanuts"},
        {"role": "assistant", "content": "Added Idli Sambar"},
        {"role": "user", "content": "swap it for something else"},
    ]
    avoid, diet = agent.stated_limits(history)
    s = FakeMCPSession(catalog, initial_cart=initial_cart)
    reply = asyncio.run(agent.rules(s, [], "swap it for something else", avoid, diet, history=history))
    # Nothing else fits all inherited constraints -> cart must stay unchanged
    assert s.cart["items"][0]["dish_id"] == "D1"
    assert s.cart["items"][0]["quantity"] == 1
    assert "raise the price or allow more time" in reply.lower()

    # Search arguments sent to MCP must have inherited max_price=300 and max_eta=30
    search_call = next(args for tool, args in s.calls if tool == "search_restaurants")
    assert search_call["max_price"] == 300
    assert search_call["max_eta"] == 30

    # When the user relaxes the price limit, Veg Thali (350, veg, no peanut, 20 min) now fits
    history2 = history + [{"role": "user", "content": "swap it for something under 400"}]
    s2 = FakeMCPSession(catalog, initial_cart=initial_cart)
    reply2 = asyncio.run(agent.rules(s2, [], "swap it for something under 400", avoid, diet, history=history2))
    assert reply2 == ""
    assert s2.cart["items"][0]["dish_id"] == "D2"
    assert s2.cart["items"][0]["quantity"] == 1


def test_swap_skips_near_identical_dosa_and_keeps_cart_if_only_variant():
    dosa_catalog = [
        {
            "id": "R1",
            "name": "Dosa Hub",
            "cuisine": "South Indian",
            "rating": 4.4,
            "dishes": [
                {"id": "D1", "name": "Mysore Masala Dosa", "veg_type": "veg", "jain_friendly": False, "allergens": [], "price": 200, "spice_level": 4, "eta_minutes": 20},
                {"id": "D2", "name": "Masala Dosa", "veg_type": "veg", "jain_friendly": False, "allergens": [], "price": 180, "spice_level": 2, "eta_minutes": 20},
                {"id": "D3", "name": "Idli Sambar", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 140, "spice_level": 1, "eta_minutes": 18},
            ],
        }
    ]
    def _fresh_dosa_cart():
        return {
            "items": [
                {
                    "dish_id": "D1",
                    "name": "Mysore Masala Dosa",
                    "restaurant": "Dosa Hub",
                    "quantity": 2,
                    "price": 200,
                    "line_total": 400,
                    "allergens": [],
                    "veg_type": "veg",
                    "jain_friendly": False,
                }
            ],
            "total": 400,
        }

    s = FakeMCPSession(dosa_catalog, initial_cart=_fresh_dosa_cart())
    reply = asyncio.run(agent.rules(s, [], "swap it", set(), "veg"))
    assert reply == ""
    assert s.cart["items"][0]["dish_id"] == "D3"
    assert s.cart["items"][0]["name"] == "Idli Sambar"
    assert s.cart["items"][0]["quantity"] == 2

    # If ONLY the near-identical variant exists, keep the original cart
    only_variant = [{**dosa_catalog[0], "dishes": dosa_catalog[0]["dishes"][:2]}]
    s2 = FakeMCPSession(only_variant, initial_cart=_fresh_dosa_cart())
    reply2 = asyncio.run(agent.rules(s2, [], "swap it", set(), "veg"))
    assert s2.cart["items"][0]["dish_id"] == "D1"
    assert s2.cart["items"][0]["quantity"] == 2
    assert "raise the price or allow more time" in reply2.lower()


def test_swap_less_spicy_no_suitable_dish_exact_message():
    catalog = [
        {
            "id": "R1",
            "name": "Spice Hub",
            "cuisine": "South Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D1", "name": "Spicy Dosa", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 200, "spice_level": 5, "eta_minutes": 20},
                # Too spicy (spice_level 4 > 2)
                {"id": "D2", "name": "Chilli Paneer", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 220, "spice_level": 4, "eta_minutes": 20},
                # Less spicy, but over price limit (350 > 300)
                {"id": "D3", "name": "Veg Thali", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 350, "spice_level": 1, "eta_minutes": 20},
                # Less spicy, but over time limit (45 > 30)
                {"id": "D4", "name": "Rava Upma", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 150, "spice_level": 1, "eta_minutes": 45},
            ],
        }
    ]
    cart = {
        "items": [
            {
                "dish_id": "D1",
                "name": "Spicy Dosa",
                "restaurant": "Spice Hub",
                "quantity": 1,
                "price": 200,
                "line_total": 200,
                "allergens": [],
                "veg_type": "veg",
                "jain_friendly": True,
            }
        ],
        "total": 200,
    }
    history = [
        {"role": "user", "content": "spicy veg food under 300 in 30 minutes"},
        {"role": "assistant", "content": "Added Spicy Dosa"},
        {"role": "user", "content": "swap for something less spicy"},
    ]
    avoid, diet = agent.stated_limits(history)
    s = FakeMCPSession(catalog, initial_cart=cart)
    reply = asyncio.run(agent.rules(s, [], "swap for something less spicy", avoid, diet, history=history))
    assert s.cart["items"][0]["dish_id"] == "D1"
    assert s.cart["items"][0]["quantity"] == 1
    assert reply == (
        "I couldn't find a less spicy option within your price and time limits. "
        "Do you want me to raise the price or allow more time?"
    )


def test_pending_approval_reply_is_friendly_with_link_not_raw_error(monkeypatch):
    from contextlib import asynccontextmanager

    class ApprovalPendingSession:
        async def call_tool(self, tool, args):
            assert tool == "place_order"
            return SimpleNamespace(
                isError=True,
                structuredContent=None,
                content=[SimpleNamespace(text="waiting for your approval: open the Twiggy approval page, approve, then confirm again")],
            )

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield ApprovalPendingSession()

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setenv("APPROVAL_URL", "http://localhost:3000/approve.html")

    pending = {"confirmation_id": "cid-123", "needs_large_confirmation": False, "items": [], "total": 250}
    state = {"pending": pending}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state))

    assert "Please approve this order on the approval page" in reply
    assert "http://localhost:3000/approve.html" in reply
    assert "then type yes again" in reply
    assert "waiting for your approval" not in reply.lower()
    assert state["pending"] == pending
    assert trace[-1]["tool"] == "place_order"
