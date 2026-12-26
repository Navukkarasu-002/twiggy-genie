"""Tests for Groq/LLM 429 retry, 400 safe logging, token compaction, and cart safety."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from twiggy import agent, web


def _resp(status: int, body: dict | str, headers: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    if isinstance(body, dict):
        return httpx.Response(status, json=body, headers=headers or {}, request=req)
    return httpx.Response(status, text=body, headers=headers or {}, request=req)


def test_parse_retry_after_numeric_and_fallback():
    assert agent._parse_retry_after("3.5", 0) == 3.5
    assert agent._parse_retry_after("999", 0) == agent.LLM_MAX_RETRY_WAIT
    assert agent._parse_retry_after(None, 0) == 2.0
    assert agent._parse_retry_after("not-a-date", 1) == 4.0


def test_429_retries_with_retry_after_then_succeeds(monkeypatch):
    slept = []

    async def fake_sleep(secs):
        slept.append(secs)

    monkeypatch.setattr(agent.asyncio, "sleep", fake_sleep)

    calls = 0

    class FakeClient:
        async def post(self, _url, headers=None, json=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _resp(429, {"error": {"message": "rate limited"}}, {"retry-after": "1.5"})
            return _resp(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    out = asyncio.run(agent._post_llm_with_retry(FakeClient(), "https://api.groq.com/openai/v1/chat/completions", "secret-key", {}))
    assert out["choices"][0]["message"]["content"] == "ok"
    assert calls == 2
    assert slept == [1.5]


def test_429_exhausted_raises_busy_message(monkeypatch):
    slept = []

    async def fake_sleep(secs):
        slept.append(secs)

    monkeypatch.setattr(agent.asyncio, "sleep", fake_sleep)

    class Always429:
        async def post(self, _url, headers=None, json=None):
            return _resp(429, {"error": {"message": "limit reached"}}, {"retry-after": "2"})

    with pytest.raises(agent.LLMError) as exc:
        asyncio.run(agent._post_llm_with_retry(Always429(), "https://api.groq.com/openai/v1/chat/completions", "secret-key", {}))
    assert exc.value.user_message == "The AI is busy. Please try again in a minute."
    assert len(slept) == agent.LLM_MAX_RETRIES
    assert all(s == 2.0 for s in slept)


def test_400_logs_error_body_without_api_key(caplog):
    secret = "gsk_SUPER_SECRET_12345"

    class Bad400:
        async def post(self, _url, headers=None, json=None):
            return _resp(400, f'{{"error":{{"message":"invalid tool_calls echoed key={secret}"}}}}')

    with caplog.at_level(logging.ERROR, logger="twiggy.agent"):
        with pytest.raises(agent.LLMError) as exc:
            asyncio.run(agent._post_llm_with_retry(Bad400(), "https://api.groq.com/openai/v1/chat/completions", secret, {}))

    assert exc.value.status_code == 400
    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert "invalid tool_calls" in caplog.text


def test_trim_messages_never_splits_tool_call_pairs_and_preserves_limits():
    history = [
        {"role": "user", "content": "I am vegetarian, allergic to peanuts, under 300 in 30 minutes"},
        {"role": "assistant", "content": "Got it"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "reply 2"},
        {"role": "user", "content": "turn 3"},
    ]
    avoid, diet = agent.stated_limits(history)
    note = agent._compact_limits_note(history, avoid, diet)
    assert "diet=veg" in note
    assert "avoid=peanut" in note
    assert "₹300" in note
    assert "30min" in note

    msgs = [
        {"role": "system", "content": "sys\n" + note},
        {"role": "user", "content": "old user"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_restaurants", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "[]"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "add_to_cart", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "{}"},
    ]
    trimmed = agent._trim_messages(msgs, max_messages=3)
    assert trimmed[0]["role"] == "system"
    assert "diet=veg" in trimmed[0]["content"]
    # First non-system message must never be an orphaned tool response
    assert trimmed[1]["role"] != "tool"
    # Tool call c2 and its tool response stay together
    tool_call_ids = {c["id"] for m in trimmed for c in (m.get("tool_calls") or [])}
    tool_reply_ids = {m["tool_call_id"] for m in trimmed if m.get("role") == "tool"}
    assert tool_reply_ids == tool_call_ids


def test_sanitize_assistant_and_compact_tool_results():
    raw_msg = {
        "role": "assistant",
        "reasoning": "internal chain of thought that bloats tokens",
        "logprobs": None,
        "tool_calls": [{"id": "fc_1", "type": "function", "function": {"name": "search_restaurants", "arguments": "{}"}}],
    }
    clean = agent._sanitize_assistant_message(raw_msg)
    assert "reasoning" not in clean
    assert "logprobs" not in clean
    assert clean["tool_calls"][0]["id"] == "fc_1"

    big_search = [
        {
            "id": f"R{i}",
            "name": f"Rest {i}",
            "cuisine": "South Indian",
            "rating": 4.5,
            "dishes": [
                {
                    "id": f"D{i}_{j}",
                    "restaurant_id": f"R{i}",
                    "name": f"Dish {j}",
                    "veg_type": "veg",
                    "spice_level": 2,
                    "allergens": [],
                    "price": 200,
                    "rating": 4.2,
                    "eta_minutes": 25,
                    "jain_friendly": False,
                }
                for j in range(3)
            ],
        }
        for i in range(5)
    ]
    compact = agent._compact_tool_result("search_restaurants", big_search)
    assert len(compact) < len(json.dumps(big_search)) * 0.6
    parsed = json.loads(compact)
    assert len(parsed) == 4
    assert len(parsed[0]["dishes"]) == 2
    assert parsed[0]["dishes"][0]["id"] == "D0_0"


def test_failed_llm_turn_restores_cart_and_pending_without_placing_order(monkeypatch):
    cart_state = {"items": [], "total": 0}
    placed_calls = []

    class FakeSession:
        async def call_tool(self, tool, args):
            if tool == "place_order":
                placed_calls.append(args)
                raise AssertionError("place_order must never be called when LLM fails")
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart_state["items"]), "total": cart_state["total"]}, content=[])
            if tool == "add_to_cart":
                if args["quantity"] == 0 and args.get("set_quantity"):
                    cart_state["items"] = [i for i in cart_state["items"] if i["dish_id"] != args["dish_id"]]
                else:
                    cart_state["items"].append({"dish_id": args["dish_id"], "name": "Dosa", "restaurant": "R1", "quantity": args["quantity"], "price": 100, "line_total": 100 * args["quantity"]})
                cart_state["total"] = sum(i["line_total"] for i in cart_state["items"])
                return SimpleNamespace(isError=False, structuredContent=dict(cart_state), content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield FakeSession()

    async def partial_then_429(s, trace, history, state, emit=None, current_cart=None):
        # Simulate LLM mutating cart before hitting 429 on next step
        await agent._call_emit(s, trace, emit, "add_to_cart", dish_id="D99", quantity=2)
        raise agent.LLMError("The AI is busy. Please try again in a minute.", status_code=429)

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "llm", partial_then_429)

    state = {}
    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "order dosa"}], state))
    assert reply == "The AI is busy. Please try again in a minute."
    assert cart_state["items"] == []  # rolled back cleanly!
    assert "pending" not in state
    assert "order_id" not in state
    assert placed_calls == []


def test_friendly_error_name_unwraps_exception_group():
    eg = BaseExceptionGroup("TaskGroup error", [httpx.ReadTimeout("timeout")])
    assert web._friendly_error_name(eg) == "ReadTimeout"


def test_tool_error_gives_plain_english_reason_instead_of_unrelated_question(monkeypatch):
    step = 0

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="add_to_cart", description="Add", inputSchema={})])

        async def call_tool(self, tool, args):
            return SimpleNamespace(
                isError=True,
                structuredContent=None,
                content=[SimpleNamespace(text="restaurant is closed")],
            )

    async def fake_post(_h, _url, _key, _payload):
        nonlocal step
        step += 1
        if step == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D1","quantity":1}'}}
            ]}}], "usage": {}}
        # Simulate LLM ignoring the tool error and asking an unrelated question
        return {"choices": [{"message": {"role": "assistant", "content": "What cuisine are you in the mood for?"}}], "usage": {}}

    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    reply = asyncio.run(agent.llm(FakeSession(), [], [{"role": "user", "content": "add D1"}], {}))
    assert "closed" in reply.lower()
    assert "what cuisine" not in reply.lower()


def test_restaurant_conflict_asks_before_clearing_and_clears_only_after_yes(monkeypatch):
    cart = {
        "items": [{"dish_id": "D1", "name": "Masala Dosa", "restaurant": "Dosa Hub", "quantity": 1, "price": 180, "line_total": 180, "allergens": [], "veg_type": "veg", "jain_friendly": False}],
        "total": 180,
    }
    dishes = {
        "D1": {"name": "Masala Dosa", "restaurant": "Dosa Hub", "price": 180},
        "D2": {"name": "Paneer Biryani", "restaurant": "Spice House", "price": 260},
    }

    class ConflictSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="add_to_cart", description="Add", inputSchema={})])

        async def call_tool(self, tool, args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "add_to_cart":
                did = args["dish_id"]
                qty = args["quantity"]
                if qty == 0 and args.get("set_quantity"):
                    cart["items"] = [i for i in cart["items"] if i["dish_id"] != did]
                    cart["total"] = sum(i["line_total"] for i in cart["items"])
                    return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
                info = dishes[did]
                if cart["items"] and cart["items"][0]["restaurant"] != info["restaurant"]:
                    return SimpleNamespace(isError=True, structuredContent=None, content=[SimpleNamespace(text="cart has items from another restaurant; remove them first")])
                cart["items"].append({"dish_id": did, "name": info["name"], "restaurant": info["restaurant"], "quantity": qty, "price": info["price"], "line_total": info["price"] * qty, "allergens": [], "veg_type": "veg", "jain_friendly": False})
                cart["total"] = sum(i["line_total"] for i in cart["items"])
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            if tool == "preview_order":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"], "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-new"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield ConflictSession()

    async def fake_post(_h, _url, _key, _payload):
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "tc1", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D2","quantity":1}'}}
        ]}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    state = {}
    reply1, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "add paneer biryani"}], state))
    assert reply1 == "Your cart has items from Dosa Hub. Clear it and add this dish?"
    assert cart["items"][0]["dish_id"] == "D1"  # NOT cleared yet!
    assert state["pending_replace"]["dish_id"] == "D2"

    # Answering "no" keeps Dosa Hub's item intact
    reply_no, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "no"}], state))
    assert "Dosa Hub" in reply_no
    assert cart["items"][0]["dish_id"] == "D1"

    # Trigger conflict again, then answer "yes" -> clears D1, adds D2, previews (does NOT place order!)
    reply2, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "add paneer biryani"}], state))
    assert reply2 == "Your cart has items from Dosa Hub. Clear it and add this dish?"
    reply_yes, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state))
    assert cart["items"] == [{"dish_id": "D2", "name": "Paneer Biryani", "restaurant": "Spice House", "quantity": 1, "price": 260, "line_total": 260, "allergens": [], "veg_type": "veg", "jain_friendly": False}]
    assert "order_id" not in state
    assert state["pending"]["confirmation_id"] == "cid-new"
    assert "Paneer Biryani" in reply_yes


def test_false_empty_cart_claim_corrected_from_latest_view_cart(monkeypatch):
    cart = {"items": [{"dish_id": "D1", "name": "Masala Dosa", "restaurant": "Dosa Hub", "quantity": 2, "price": 180, "line_total": 360, "allergens": [], "veg_type": "veg", "jain_friendly": False}], "total": 360}
    seen_system = []

    class CartSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="view_cart", description="Cart", inputSchema={})])

        async def call_tool(self, tool, _args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield CartSession()

    async def fake_post(_h, _url, _key, payload):
        seen_system.append(payload["messages"][0]["content"])
        return {"choices": [{"message": {"role": "assistant", "content": "Your cart is empty right now."}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "what is in my cart?"}], {}))
    assert "2 x Masala Dosa (Dosa Hub)" in seen_system[0]
    assert "not empty" in reply.lower()
    assert "Masala Dosa" in reply
    assert "360" in reply


def test_remembers_last_dishes_and_add_first_one_adds_exact_first(monkeypatch):
    cart = {"items": [], "total": 0}
    search_results = [
        {"id": "R1", "name": "Tadka Cafe", "cuisine": "North Indian", "rating": 4.6, "dishes": [
            {"id": "D101", "name": "Kadai Paneer", "price": 272, "eta_minutes": 25, "veg_type": "veg", "spice_level": 4, "allergens": ["dairy"], "jain_friendly": False},
            {"id": "D102", "name": "Dal Makhani", "price": 240, "eta_minutes": 25, "veg_type": "veg", "spice_level": 2, "allergens": ["dairy"], "jain_friendly": False},
        ]}
    ]

    class SearchSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "search_restaurants":
                return SimpleNamespace(isError=False, structuredContent=search_results, content=[])
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "add_to_cart":
                cart["items"].append({"dish_id": args["dish_id"], "name": "Kadai Paneer", "restaurant": "Tadka Cafe", "quantity": args["quantity"], "price": 272, "line_total": 272 * args["quantity"], "allergens": ["dairy"], "veg_type": "veg", "jain_friendly": False})
                cart["total"] = sum(i["line_total"] for i in cart["items"])
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            if tool == "preview_order":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"], "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-first"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield SearchSession()

    calls = 0

    async def fake_post(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"veg_only":true}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "1. Kadai Paneer 2. Dal Makhani"}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "show veg food"}], state))
    assert [d["id"] for d in state["last_dishes"]] == ["D101", "D102"]

    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "add the first one"}], state))
    assert cart["items"][0]["dish_id"] == "D101"
    assert cart["items"][0]["quantity"] == 1
    assert state["pending"]["confirmation_id"] == "cid-first"
    assert "Kadai Paneer" in reply


def test_llm_swap_less_spicy_no_suitable_dish_keeps_cart_and_exact_message(monkeypatch):
    cart = {
        "items": [{"dish_id": "D1", "name": "Spicy Dosa", "restaurant": "Spice Hub", "quantity": 1, "price": 200, "line_total": 200, "allergens": [], "veg_type": "veg", "jain_friendly": True}],
        "total": 200,
    }

    class SwapSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                return SimpleNamespace(isError=False, structuredContent=[], content=[])
            raise AssertionError(f"Cart must not be modified on failed swap: {tool} {args}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield SwapSession()

    calls = 0

    async def fake_post(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"max_spice":2,"max_price":250,"max_eta":30}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "Nothing matched your search."}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    history = [
        {"role": "user", "content": "spicy veg dosa under 250 in 30 min"},
        {"role": "assistant", "content": "Added Spicy Dosa"},
        {"role": "user", "content": "swap for something less spicy"},
    ]
    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, {}))
    assert cart["items"][0]["dish_id"] == "D1"
    assert reply == (
        "I couldn't find a less spicy option within your limits. "
        "Should I raise the price or allow more time?"
    )


def test_system_prompt_requires_add_preview_yes_and_no_silent_substitution():
    s = agent.SYSTEM.lower()
    assert "add_to_cart" in s
    assert "preview_order" in s
    assert "ask the user for yes" in s
    assert "something nice" in s
    assert "do not add a substitute without asking" in s
    assert "never order without yes" in s


def test_fake_llm_adds_safe_match_previews_and_never_orders_without_yes(monkeypatch):
    cart = {"items": [], "total": 0}
    placed = []
    seen_system = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
                SimpleNamespace(name="preview_order", description="Preview", inputSchema={}),
                SimpleNamespace(name="place_order", description="Place", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "place_order":
                placed.append(args)
                raise AssertionError("Must never place order without yes")
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                return SimpleNamespace(isError=False, structuredContent=[
                    {"id": "R1", "name": "Spice Hub", "cuisine": "South Indian", "dishes": [
                        {"id": "D1", "name": "Masala Dosa", "price": 180, "eta_minutes": 20, "veg_type": "veg", "spice_level": 2, "allergens": []}
                    ]}
                ], content=[])
            if tool == "add_to_cart":
                cart["items"].append({"dish_id": "D1", "name": "Masala Dosa", "restaurant": "Spice Hub", "quantity": args["quantity"], "price": 180, "line_total": 180 * args["quantity"], "allergens": [], "veg_type": "veg", "jain_friendly": False})
                cart["total"] = sum(i["line_total"] for i in cart["items"])
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            if tool == "preview_order":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"], "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-fake"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield FakeSession()

    step = 0

    async def fake_post(_h, _url, _key, payload):
        nonlocal step
        step += 1
        seen_system.append(payload["messages"][0]["content"])
        if step == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"veg_only":true,"max_price":300}'}}
            ]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        if step == 2:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D1","quantity":1}'}}
            ]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        return {"choices": [{"message": {"role": "assistant", "content": "Added Masala Dosa."}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")

    state = {}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "veg dinner under 300"}], state))
    assert seen_system[0].startswith(agent.SYSTEM)
    assert cart["items"][0]["dish_id"] == "D1"
    assert state["pending"]["confirmation_id"] == "cid-fake"
    assert "order_id" not in state
    assert placed == []
    assert "yes" in reply.lower()
    assert any(t["tool"] == "preview_order" for t in trace)
    assert not any(t["tool"] == "place_order" for t in trace)


def test_strip_meal_words_in_llm_search_preserves_diet_and_price(monkeypatch):
    seen_args = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "search_restaurants":
                seen_args.append(args)
                return SimpleNamespace(isError=False, structuredContent=[], content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    calls = 0

    async def fake_post(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"dish":"lunch","veg_only":true,"max_price":300}'}}
            ]}}], "usage": {}}
        if calls == 2:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s2", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"dish":"veg dinner biryani","max_price":350}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}], "usage": {}}

    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert agent._strip_meal_words("breakfast") is None
    assert agent._strip_meal_words("snack food") is None
    assert agent._strip_meal_words("jain meal") == "jain"

    asyncio.run(agent.llm(FakeSession(), [], [{"role": "user", "content": "light jain lunch"}], {}))
    assert seen_args[0] == {"veg_only": True, "max_price": 300}
    assert seen_args[1] == {"dish": "veg biryani", "max_price": 350}


def test_tool_use_failed_retries_only_that_call_at_most_twice_and_no_double_add():
    calls = 0

    class ToolFailThenOK:
        async def post(self, _url, headers=None, json=None):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return _resp(400, '{"error":{"code":"tool_use_failed","message":"Failed to parse tool call arguments as JSON"}}')
            return _resp(200, {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]})

    out = asyncio.run(agent._post_llm_with_retry(ToolFailThenOK(), "https://api.groq.com/openai/v1/chat/completions", "k", {}))
    assert out["choices"][0]["message"]["content"] == "recovered"
    assert calls == 3  # 1 initial + 2 retries

    always_calls = 0

    class AlwaysToolFail:
        async def post(self, _url, headers=None, json=None):
            nonlocal always_calls
            always_calls += 1
            return _resp(400, '{"error":{"code":"tool_use_failed","message":"bad json"}}')

    with pytest.raises(agent.LLMError) as exc:
        asyncio.run(agent._post_llm_with_retry(AlwaysToolFail(), "https://api.groq.com/openai/v1/chat/completions", "k", {}))
    assert exc.value.status_code == 400
    assert always_calls == 3  # 1 initial + max 2 retries


def test_llm_never_adds_same_dish_twice_in_one_turn(monkeypatch):
    add_calls = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="add_to_cart", description="Add", inputSchema={})])

        async def call_tool(self, tool, args):
            if tool == "add_to_cart":
                add_calls.append(args)
                return SimpleNamespace(isError=False, structuredContent={"items": [{"dish_id": "D0011", "name": "Dosa", "restaurant": "R1", "quantity": 1, "price": 150, "line_total": 150}], "total": 150}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    calls = 0

    async def fake_post(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a1", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D0011","quantity":1}'}}
            ]}}], "usage": {}}
        if calls == 2:
            # Duplicate add_to_cart for same dish_id in same turn must be skipped
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a2", "type": "function", "function": {"name": "add_to_cart", "arguments": '{"dish_id":"D0011","quantity":1}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "Added."}}], "usage": {}}

    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    asyncio.run(agent.llm(FakeSession(), [], [{"role": "user", "content": "add dosa"}], {}))
    assert len(add_calls) == 1


def test_dessert_category_expands_to_real_desserts_preserving_limits(monkeypatch):
    seen_args = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(name="search_restaurants", description="Search", inputSchema={})])

        async def call_tool(self, tool, args):
            if tool == "search_restaurants":
                seen_args.append(args)
                return SimpleNamespace(isError=False, structuredContent=[], content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    calls = 0

    async def fake_post(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "d1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"dish":"dessert","max_price":150}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "No dessert found."}}], "usage": {}}

    monkeypatch.setattr(agent, "_post_llm_with_retry", fake_post)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert agent._strip_meal_words("dessert") == agent.DESSERT_QUERY
    asyncio.run(agent.llm(FakeSession(), [], [{"role": "user", "content": "a dessert under 150"}], {}))
    assert seen_args[0] == {"dish": agent.DESSERT_QUERY, "max_price": 150}


def test_diet_or_allergy_request_searches_and_adds_safe_dish_if_model_skips_search(monkeypatch):
    cart = {"items": [], "total": 0}
    placed = []

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "place_order":
                placed.append(args)
                raise AssertionError("Must never place order without yes")
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                assert args.get("veg_only") is True
                return SimpleNamespace(isError=False, structuredContent=[
                    {"id": "R1", "name": "Jain Kitchen", "cuisine": "Healthy", "dishes": [
                        {"id": "D_BAD", "name": "Wheat Roti", "price": 100, "eta_minutes": 20, "veg_type": "veg", "spice_level": 1, "allergens": ["gluten"], "jain_friendly": True},
                        {"id": "D_OK", "name": "Quinoa Salad", "price": 220, "eta_minutes": 20, "veg_type": "veg", "spice_level": 1, "allergens": [], "jain_friendly": True},
                    ]}
                ], content=[])
            if tool == "add_to_cart":
                cart["items"].append({"dish_id": args["dish_id"], "name": "Quinoa Salad", "restaurant": "Jain Kitchen", "quantity": 1, "price": 220, "line_total": 220, "allergens": [], "veg_type": "veg", "jain_friendly": True})
                cart["total"] = 220
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            if tool == "preview_order":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": 220, "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-jain"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield FakeSession()

    async def lazy_llm(_h, _url, _key, _payload):
        # Model skips search and asks what dish to order
        return {"choices": [{"message": {"role": "assistant", "content": "What dish would you like to order?"}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", lazy_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    state = {}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "jain food, gluten free"}], state))
    assert cart["items"][0]["dish_id"] == "D_OK"
    assert state["pending"]["confirmation_id"] == "cid-jain"
    assert "order_id" not in state
    assert placed == []
    assert "yes" in reply.lower()
    assert any(t["tool"] == "search_restaurants" for t in trace)

    # Vague request "something nice" must still get one clarifying question and leave cart empty
    cart2 = {"items": [], "total": 0}
    cart.clear()
    cart.update(cart2)
    state2 = {}
    assert agent._has_actionable_diet_or_allergy("something nice") is False
    reply2, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "something nice"}], state2))
    assert reply2.count("?") == 1
    assert cart["items"] == []


def test_dessert_fallback_searches_all_desserts_and_previews_or_says_none(monkeypatch):
    cart = {"items": [], "total": 0}
    seen_search = []
    available = True

    class DessertSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="search_restaurants", description="Search", inputSchema={}),
                SimpleNamespace(name="add_to_cart", description="Add", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                seen_search.append(args)
                if args.get("dish") == agent.DESSERT_QUERY and available:
                    return SimpleNamespace(isError=False, structuredContent=[
                        {"id": "R1", "name": "Sweet Spot", "cuisine": "Desserts", "dishes": [
                            {"id": "D_NUT", "name": "Almond Barfi", "price": 120, "eta_minutes": 20, "veg_type": "veg", "spice_level": 0, "allergens": ["tree_nut"]},
                            {"id": "D_OK", "name": "Fruit Custard", "price": 110, "eta_minutes": 20, "veg_type": "veg", "spice_level": 0, "allergens": []},
                        ]}
                    ], content=[])
                return SimpleNamespace(isError=False, structuredContent=[], content=[])
            if tool == "add_to_cart":
                cart["items"].append({"dish_id": args["dish_id"], "name": "Fruit Custard", "restaurant": "Sweet Spot", "quantity": 1, "price": 110, "line_total": 110, "allergens": [], "veg_type": "veg", "jain_friendly": True})
                cart["total"] = 110
                return SimpleNamespace(isError=False, structuredContent=dict(cart), content=[])
            if tool == "preview_order":
                return SimpleNamespace(isError=False, structuredContent={"items": list(cart["items"]), "total": 110, "over_budget": False, "needs_large_confirmation": False, "confirmation_id": "cid-des"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield DessertSession()

    calls = 0

    async def model_misses_dessert(_h, _url, _key, _payload):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s1", "type": "function", "function": {"name": "search_restaurants", "arguments": '{"dish":"kheer","max_price":150}'}}
            ]}}], "usage": {}}
        return {"choices": [{"message": {"role": "assistant", "content": "Let me know what you'd like."}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", model_misses_dessert)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    state = {}
    history = [{"role": "user", "content": "a dessert under 150, veg, no tree nuts"}]
    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert any(a == {"dish": agent.DESSERT_QUERY, "veg_only": True, "max_price": 150} for a in seen_search)
    assert cart["items"][0]["dish_id"] == "D_OK"
    assert state["pending"]["confirmation_id"] == "cid-des"
    assert "order_id" not in state
    assert "yes" in reply.lower()

    # When NO safe dessert exists, cart stays empty and reply says so clearly
    available = False
    cart["items"].clear()
    cart["total"] = 0
    calls = 0
    state2 = {}
    reply2, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state2))
    assert cart["items"] == []
    assert "couldn't find a safe dessert" in reply2.lower()


def test_fake_llm_order_placed_claim_is_blocked(monkeypatch):
    class EmptySession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="view_cart", description="Cart", inputSchema={}),
            ])

        async def call_tool(self, tool, _args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [], "total": 0}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield EmptySession()

    async def hallucinating_llm(_h, _url, _key, _payload):
        return {"choices": [{"message": {"role": "assistant", "content": "Your order has been placed! Order #99 is confirmed."}}], "usage": {}}

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", hallucinating_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    state = {}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "did you order it?"}], state))
    assert reply == agent._ORDER_PLACED_BLOCKED_MSG
    assert "order_id" not in state
    assert not any(t["tool"] == "place_order" for t in trace)

    assert agent._claims_order_placed("Your order has been placed!") is True
    assert agent._claims_order_placed("I've placed your order.") is True
    assert agent._claims_order_placed("Order confirmed!") is True
    assert agent._claims_order_placed("I have not placed your order yet.") is False
    assert agent._claims_order_placed("Reply yes to place your order.") is False


def test_yes_requires_valid_preview_and_uses_code_for_place_order(monkeypatch):
    place_calls = []
    approval_required = True

    class OrderSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[])

        async def call_tool(self, tool, args):
            if tool == "place_order":
                place_calls.append(args)
                if approval_required:
                    return SimpleNamespace(isError=True, content=[SimpleNamespace(text="waiting for your approval: open approve page")])
                return SimpleNamespace(isError=False, structuredContent={"order_id": 77, "status": "PLACED", "total": 440}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield OrderSession()

    async def should_not_call_llm(*_args, **_kwargs):
        raise AssertionError("LLM must not be called on 'yes'")

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", should_not_call_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    # 1. No preview -> says nothing was ordered, never calls LLM or place_order
    state_empty = {}
    reply_empty, trace_empty = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state_empty))
    assert "nothing was ordered" in reply_empty.lower()
    assert not any(t["tool"] == "place_order" for t in trace_empty)
    assert place_calls == []

    # 2. Preview missing confirmation_id (and not needs_large_confirmation) -> nothing ordered
    state_invalid = {"pending": {"total": 220, "needs_large_confirmation": False, "confirmation_id": None}}
    reply_invalid, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state_invalid))
    assert "nothing was ordered" in reply_invalid.lower()
    assert place_calls == []

    # 3. Valid preview, approval still missing -> calls place_order, keeps pending, asks to approve
    state_valid = {"pending": {"total": 440, "needs_large_confirmation": False, "confirmation_id": "cid-77"}}
    reply_wait, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state_valid))
    assert place_calls == [{"confirmation_id": "cid-77"}]
    assert "approve" in reply_wait.lower()
    assert state_valid["pending"]["confirmation_id"] == "cid-77"
    assert "order_id" not in state_valid

    # 4. After approval, "yes" places order and code writes the order-placed message
    approval_required = False
    reply_ok, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state_valid))
    assert state_valid["order_id"] == 77
    assert reply_ok == "Order #77 is PLACED. Total ₹440."


def test_place_order_missing_order_id_does_not_claim_placed(monkeypatch):
    class BadOrderSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[])

        async def call_tool(self, tool, _args):
            if tool == "place_order":
                return SimpleNamespace(isError=False, structuredContent={"status": "PLACED", "total": 220}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield BadOrderSession()

    monkeypatch.setattr(agent, "session", fake_session)
    state = {"pending": {"total": 220, "needs_large_confirmation": False, "confirmation_id": "cid-bad"}}
    reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "yes"}], state))
    assert "nothing was ordered" in reply.lower()
    assert "order_id" not in state


def test_make_it_two_exceeds_budget_warns_and_repreviews_without_llm(monkeypatch):
    cart = {
        "items": [{
            "dish_id": "D1",
            "name": "Paneer Butter Masala",
            "restaurant": "Spice Hub",
            "quantity": 1,
            "price": 220,
            "line_total": 220,
            "allergens": [],
            "veg_type": "veg",
            "jain_friendly": False,
        }],
        "total": 220,
    }
    preview_calls = 0

    class CartSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[])

        async def call_tool(self, tool, args):
            nonlocal preview_calls
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "add_to_cart":
                assert args == {"dish_id": "D1", "quantity": 2, "set_quantity": True}
                cart["items"][0]["quantity"] = 2
                cart["items"][0]["line_total"] = 440
                cart["total"] = 440
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "preview_order":
                preview_calls += 1
                return SimpleNamespace(isError=False, structuredContent={
                    "items": [dict(i) for i in cart["items"]],
                    "total": 440,
                    "over_budget": False,  # profile budget higher, chat budget was 300
                    "needs_large_confirmation": False,
                    "confirmation_id": "cid-qty2",
                }, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield CartSession()

    async def should_not_call_llm(*_args, **_kwargs):
        raise AssertionError("LLM must not refuse 'make it two'")

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", should_not_call_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    state = {"pending": {"confirmation_id": "cid-old", "needs_large_confirmation": False, "total": 220}}
    history = [
        {"role": "user", "content": "veg food under 300"},
        {"role": "user", "content": "make it two"},
    ]
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert cart["items"][0]["quantity"] == 2
    assert cart["total"] == 440
    assert preview_calls == 1
    assert state["pending"]["confirmation_id"] == "cid-qty2"
    assert "warning:" in reply.lower()
    assert "300" in reply
    assert "yes" in reply.lower()
    assert not any(t["tool"] == "place_order" for t in trace)


def test_add_first_one_with_no_earlier_list_asks_which_dish(monkeypatch):
    class EmptyListSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[])

        async def call_tool(self, tool, _args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [], "total": 0}, content=[])
            raise AssertionError(f"Must not search or add when no earlier dish list exists: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield EmptyListSession()

    async def should_not_call_llm(*_args, **_kwargs):
        raise AssertionError("LLM must not pick a random dish for 'add the first one'")

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: True)
    monkeypatch.setattr(agent, "_post_llm_with_retry", should_not_call_llm)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")

    state = {}
    reply, trace = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "add the first one"}], state))
    assert "which dish" in reply.lower()
    assert not any(t["tool"] in ("add_to_cart", "search_restaurants", "place_order") for t in trace)
