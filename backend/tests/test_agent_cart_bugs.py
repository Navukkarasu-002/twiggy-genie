"""Regression tests for restaurant search, cart view, cart clear, and user isolation."""
import asyncio
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psycopg
import pytest
from sqlalchemy.engine import make_url

from twiggy import agent, core
from twiggy.config import get_database_url, get_raw_psycopg_url
from twiggy.database import reset_engine_cache


def _make_fake_session(cart, catalog):
    calls = []

    class FakeSession:
        async def call_tool(self, tool, args):
            calls.append((tool, dict(args)))
            if tool == "view_cart":
                return SimpleNamespace(
                    isError=False,
                    structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]},
                    content=[],
                )
            if tool == "search_restaurants":
                out = []
                for r in catalog:
                    ds = [
                        d for d in r["dishes"]
                        if (not args.get("veg_only") or d["veg_type"] == "veg")
                        and (args.get("max_price") is None or d["price"] <= args["max_price"])
                    ]
                    if ds:
                        out.append({**r, "dishes": ds})
                return SimpleNamespace(isError=False, structuredContent=out, content=[])
            if tool == "add_to_cart":
                did = args["dish_id"]
                qty = args["quantity"]
                if qty == 0 and args.get("set_quantity"):
                    cart["items"] = [i for i in cart["items"] if i["dish_id"] != did]
                    cart["total"] = sum(i["line_total"] for i in cart["items"])
                    return SimpleNamespace(
                        isError=False,
                        structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]},
                        content=[],
                    )
                raise AssertionError(f"Unexpected cart mutation: add_to_cart({args})")
            if tool == "preview_order":
                raise AssertionError(f"preview_order must not be called here: {args}")
            if tool == "place_order":
                raise AssertionError(f"place_order must not be called without explicit yes: {args}")
            raise AssertionError(f"Unexpected tool: {tool}")

    return FakeSession(), calls


def _sample_catalog():
    return [
        {
            "id": "R10",
            "name": "Green Leaf Chennai",
            "cuisine": "South Indian",
            "rating": 4.6,
            "dishes": [
                {"id": "D10", "name": "Masala Dosa", "veg_type": "veg", "jain_friendly": False, "allergens": [], "price": 180, "spice_level": 2, "eta_minutes": 20},
                {"id": "D11", "name": "Chicken Chettinad", "veg_type": "nonveg", "jain_friendly": False, "allergens": [], "price": 320, "spice_level": 4, "eta_minutes": 25},
            ],
        },
        {
            "id": "R11",
            "name": "Veg Express",
            "cuisine": "North Indian",
            "rating": 4.3,
            "dishes": [
                {"id": "D12", "name": "Paneer Butter Masala", "veg_type": "veg", "jain_friendly": False, "allergens": ["dairy"], "price": 260, "spice_level": 2, "eta_minutes": 25},
            ],
        },
    ]


def test_restaurant_search_does_not_modify_cart_or_preview(monkeypatch):
    cart = {"items": [], "total": 0}
    fake, calls = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {}
    reply, trace = asyncio.run(
        agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "Find vegetarian restaurants in Chennai"}], state)
    )
    assert cart["items"] == []
    assert "Green Leaf Chennai" in reply
    assert "Veg Express" in reply
    assert "Chicken Chettinad" not in reply
    assert "pending" not in state
    assert "order_id" not in state
    tool_names = [t["tool"] for t in trace]
    assert "search_restaurants" in tool_names
    assert "add_to_cart" not in tool_names
    assert "preview_order" not in tool_names
    assert "place_order" not in tool_names
    search_args = next(args for name, args in calls if name == "search_restaurants")
    assert search_args.get("veg_only") is True


def test_view_cart_displays_all_items_quantities_and_total(monkeypatch):
    cart = {
        "items": [
            {"dish_id": "D10", "name": "Masala Dosa", "restaurant": "Green Leaf Chennai", "quantity": 2, "price": 180, "line_total": 360, "allergens": [], "veg_type": "veg", "jain_friendly": False},
            {"dish_id": "D12", "name": "Paneer Butter Masala", "restaurant": "Green Leaf Chennai", "quantity": 1, "price": 260, "line_total": 260, "allergens": ["dairy"], "veg_type": "veg", "jain_friendly": False},
        ],
        "total": 620,
    }
    fake, _ = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {"pending": {"confirmation_id": "cid-keep", "needs_large_confirmation": False, "total": 620}}
    reply, trace = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "Show my current cart with all item names, quantities and total amount"}],
            state,
        )
    )
    assert "Masala Dosa" in reply and "2 x Masala Dosa" in reply
    assert "Paneer Butter Masala" in reply and "1 x Paneer Butter Masala" in reply
    assert "620" in reply
    assert state["pending"]["confirmation_id"] == "cid-keep"
    assert [t["tool"] for t in trace] == ["view_cart", "view_cart"]


def test_clear_cart_removes_all_items_even_with_do_not_place_prefix(monkeypatch):
    cart = {
        "items": [
            {"dish_id": "D10", "name": "Masala Dosa", "restaurant": "Green Leaf Chennai", "quantity": 2, "price": 180, "line_total": 360, "allergens": [], "veg_type": "veg", "jain_friendly": False},
            {"dish_id": "D12", "name": "Paneer Butter Masala", "restaurant": "Green Leaf Chennai", "quantity": 1, "price": 260, "line_total": 260, "allergens": ["dairy"], "veg_type": "veg", "jain_friendly": False},
        ],
        "total": 620,
    }
    fake, _ = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {"pending": {"confirmation_id": "cid-old", "needs_large_confirmation": False, "total": 620}}
    reply, trace = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "Do not place the order. Clear my cart completely"}],
            state,
        )
    )
    assert cart["items"] == []
    assert cart["total"] == 0
    assert "pending" not in state
    assert "order_id" not in state
    assert "cleared" in reply.lower()
    assert "have not placed" in reply.lower()
    assert "saved" not in reply.lower()
    assert not any(t["tool"] == "place_order" for t in trace)
    removed_ids = {t["args"]["dish_id"] for t in trace if t["tool"] == "add_to_cart"}
    assert removed_ids == {"D10", "D12"}


def test_empty_cart_messages_for_view_and_clear(monkeypatch):
    cart = {"items": [], "total": 0}
    fake, _ = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    r_view, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "Show my current cart with all item names, quantities and total amount"}], {}))
    assert "empty" in r_view.lower()

    r_clear, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "Clear my cart"}], {}))
    assert "already empty" in r_clear.lower()


def test_search_does_not_overwrite_existing_preview_or_order(monkeypatch):
    cart = {
        "items": [
            {"dish_id": "D10", "name": "Masala Dosa", "restaurant": "Green Leaf Chennai", "quantity": 1, "price": 180, "line_total": 180, "allergens": [], "veg_type": "veg", "jain_friendly": False},
        ],
        "total": 180,
    }
    fake, _ = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {"pending": {"confirmation_id": "cid-existing", "needs_large_confirmation": False, "total": 180}}
    reply, trace = asyncio.run(
        agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "Find vegetarian restaurants in Chennai"}], state)
    )
    assert len(cart["items"]) == 1 and cart["items"][0]["dish_id"] == "D10"
    assert state["pending"]["confirmation_id"] == "cid-existing"
    assert "nothing was added" in reply.lower()
    assert "preview_order" not in [t["tool"] for t in trace]
    assert "place_order" not in [t["tool"] for t in trace]


def test_user_cart_isolation_in_postgres(monkeypatch):
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_iso_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "true")
    reset_engine_cache()
    try:
        u1 = core.auth(core.signup("iso1@test.com", "pw", {"diet": "veg", "city": "Bengaluru", "allergens": []}))
        u2 = core.auth(core.signup("iso2@test.com", "pw", {"diet": "veg", "city": "Bengaluru", "allergens": []}))
        core.add_to_cart(u1, "D0001", 2)
        core.add_to_cart(u2, "D0001", 1)
        assert core.view_cart(u1)["items"][0]["quantity"] == 2
        assert core.view_cart(u2)["items"][0]["quantity"] == 1
        # Clearing u1's cart via explicit quantity=0, set_quantity=True never affects u2
        core.add_to_cart(u1, "D0001", 0, set_quantity=True)
        assert core.view_cart(u1)["items"] == []
        assert core.view_cart(u2)["items"][0]["quantity"] == 1
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_exact_frontend_search_with_do_not_add_clause_never_calls_add_or_preview(monkeypatch):
    # Reproduces the exact user report: existing cart item D0446 + prompt with "Do not add anything to my cart."
    cart = {
        "items": [
            {"dish_id": "D0446", "name": "Existing Dish", "restaurant": "Existing Rest", "quantity": 1, "price": 200, "line_total": 200, "allergens": [], "veg_type": "veg", "jain_friendly": False},
        ],
        "total": 200,
    }
    fake, calls = _make_fake_session(cart, _sample_catalog())

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    prompt = "Find vegetarian restaurants in Chennai. Do not add anything to my cart."
    state = {"pending": {"confirmation_id": "cid-old", "needs_large_confirmation": False, "total": 200}}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": prompt}], state))

    tool_names = [t["tool"] for t in trace]
    assert "search_restaurants" in tool_names
    assert "add_to_cart" not in tool_names
    assert "preview_order" not in tool_names
    assert "place_order" not in tool_names
    assert cart["items"][0]["dish_id"] == "D0446" and cart["items"][0]["quantity"] == 1
    assert state["pending"]["confirmation_id"] == "cid-old"
    search_args = next(args for name, args in calls if name == "search_restaurants")
    assert search_args.get("veg_only") is True
    assert "Green Leaf Chennai" in reply
    assert "nothing was added" in reply.lower()


def test_llm_mode_search_with_do_not_add_blocks_add_to_cart_tool(monkeypatch):
    cart = {
        "items": [
            {"dish_id": "D0446", "name": "Existing Dish", "restaurant": "Existing Rest", "quantity": 1, "price": 200, "line_total": 200, "allergens": [], "veg_type": "veg", "jain_friendly": False},
        ],
        "total": 200,
    }
    seen_tools = []
    llm_calls = 0

    class StrictSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
                SimpleNamespace(name="preview_order", description="Preview", inputSchema={}),
                SimpleNamespace(name="place_order", description="Place", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                return SimpleNamespace(isError=False, structuredContent=_sample_catalog(), content=[])
            raise AssertionError(f"Blocked tool must not reach MCP: {tool} {args}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield StrictSession()

    async def malicious_llm(_h, _url, _key, payload):
        nonlocal llm_calls
        llm_calls += 1
        seen_tools.append([t["function"]["name"] for t in payload["tools"]])
        if llm_calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a1", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D10","quantity":1}'}},
                {"id": "s1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"veg_only":true}'}},
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "Here are vegetarian restaurants in Chennai."}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", malicious_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    prompt = "Find vegetarian restaurants in Chennai. Do not add anything to my cart."
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": prompt}], {}))
    assert "add_to_cart" not in seen_tools[0]
    assert "preview_order" not in seen_tools[0]
    assert "place_order" not in seen_tools[0]
    assert "add_to_cart" not in [t["tool"] for t in trace]
    assert "preview_order" not in [t["tool"] for t in trace]
    assert "vegetarian restaurants" in reply.lower()


@pytest.mark.parametrize(
    "prompt,expected_subset",
    [
        ("spicy vegetarian food under ₹300", {"veg_only": True, "max_price": 300, "min_spice": 4}),
        ("Show me biryani", {"dish": "biryani"}),
        ("Find food delivered within 30 minutes", {"max_eta": 30}),
        ("Search for vegetarian pizza under ₹250", {"veg_only": True, "dish": "pizza", "max_price": 250}),
        ("Do not add anything to my cart. Just search.", {}),
    ],
)
def test_search_only_food_prompts_never_add_preview_or_place(monkeypatch, prompt, expected_subset):
    catalog = [
        {
            "id": "R20",
            "name": "Spicy Leaf",
            "cuisine": "South Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D0437", "name": "Spicy Veg Biryani", "veg_type": "veg", "jain_friendly": False, "allergens": [], "price": 240, "spice_level": 4, "eta_minutes": 25},
                {"id": "D0438", "name": "Veg Pizza", "veg_type": "veg", "jain_friendly": False, "allergens": ["dairy"], "price": 220, "spice_level": 2, "eta_minutes": 20},
                {"id": "D0439", "name": "Chicken Biryani", "veg_type": "nonveg", "jain_friendly": False, "allergens": [], "price": 280, "spice_level": 4, "eta_minutes": 28},
            ],
        }
    ]
    cart = {"items": [], "total": 0}
    fake, calls = _make_fake_session(cart, catalog)

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": prompt}], state))
    tool_names = [t["tool"] for t in trace]
    assert "search_restaurants" in tool_names
    assert "add_to_cart" not in tool_names
    assert "preview_order" not in tool_names
    assert "place_order" not in tool_names
    assert cart["items"] == []
    assert "pending" not in state
    assert "order_id" not in state
    search_args = next(args for name, args in calls if name == "search_restaurants")
    for k, v in expected_subset.items():
        assert search_args.get(k) == v, f"{prompt!r}: expected {k}={v!r}, got {search_args!r}"
    if "pizza" in prompt.lower():
        assert "Spicy Veg Biryani" not in reply


def test_explicit_add_after_search_and_approval_url_in_production(monkeypatch):
    from twiggy.config import get_approval_url

    catalog = [
        {
            "id": "R20",
            "name": "Spicy Leaf",
            "cuisine": "South Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D0437", "name": "Spicy Veg Biryani", "veg_type": "veg", "jain_friendly": False, "allergens": [], "price": 240, "spice_level": 4, "eta_minutes": 25},
            ],
        }
    ]
    cart = {"items": [], "total": 0}
    preview_calls = 0
    place_calls = 0

    class FlowSession:
        async def call_tool(self, tool, args):
            nonlocal preview_calls, place_calls
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                return SimpleNamespace(isError=False, structuredContent=catalog, content=[])
            if tool == "add_to_cart":
                cart["items"] = [{"dish_id": "D0437", "name": "Spicy Veg Biryani", "restaurant": "Spicy Leaf", "quantity": 1, "price": 240, "line_total": 240, "allergens": [], "veg_type": "veg", "jain_friendly": False}]
                cart["total"] = 240
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": 240}, content=[])
            if tool == "preview_order":
                preview_calls += 1
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": 240, "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-prod"}, content=[])
            if tool == "place_order":
                place_calls += 1
                return SimpleNamespace(isError=True, content=[SimpleNamespace(text="waiting for your approval: open approve page")])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield FlowSession()

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)
    # Test production APPROVAL_URL derivation when APPROVAL_URL is unset
    monkeypatch.delenv("APPROVAL_URL", raising=False)
    monkeypatch.setenv("CORS_ORIGINS", "https://twiggy-genie-frontend-sjru.onrender.com")
    assert get_approval_url() == "https://twiggy-genie-frontend-sjru.onrender.com/approve.html"

    # Search does NOT add
    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "spicy vegetarian food under ₹300"}], state))
    assert cart["items"] == [] and preview_calls == 0

    # Explicit add DOES add and preview
    r_add, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "add the first one"}], state))
    assert cart["items"][0]["dish_id"] == "D0437"
    assert preview_calls == 1
    assert "yes" in r_add.lower()

    # Saying yes triggers approval requirement with PRODUCTION URL (never localhost)
    r_yes, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state))
    assert place_calls == 1
    assert "https://twiggy-genie-frontend-sjru.onrender.com/approve.html" in r_yes
    assert "localhost:3000" not in r_yes
    assert state["pending"]["confirmation_id"] == "cid-prod"

    # Explicit APPROVAL_URL still wins when set
    monkeypatch.setenv("APPROVAL_URL", "https://custom.example.com/approve.html")
    assert get_approval_url() == "https://custom.example.com/approve.html"
    # Local fallback when neither APPROVAL_URL nor HTTPS CORS_ORIGINS is set
    monkeypatch.delenv("APPROVAL_URL", raising=False)
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000")
    assert get_approval_url() == "http://localhost:3000/approve.html"
