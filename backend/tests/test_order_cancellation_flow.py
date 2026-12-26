"""Regression tests for multi-turn and single-turn order cancellation flow."""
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


def _make_cancel_session(orders: dict[int, dict], late_ids: set[int] | None = None):
    calls = []
    late = late_ids or set()

    class CancelSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="cancel_order", description="Cancel order", inputSchema={}),
                SimpleNamespace(name="view_cart", description="View cart", inputSchema={}),
            ])

        async def call_tool(self, tool, args):
            calls.append((tool, dict(args)))
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [], "total": 0}, content=[])
            if tool == "cancel_order":
                oid = args["order_id"]
                if oid not in orders:
                    return SimpleNamespace(
                        isError=True,
                        structuredContent=None,
                        content=[SimpleNamespace(text="Error executing tool cancel_order: order not found")],
                    )
                if oid in late:
                    return SimpleNamespace(
                        isError=True,
                        structuredContent=None,
                        content=[SimpleNamespace(text="Error executing tool cancel_order: too late to cancel")],
                    )
                orders[oid]["status"] = "CANCELLED"
                return SimpleNamespace(isError=False, structuredContent=dict(orders[oid]), content=[])
            raise AssertionError(f"Unexpected tool call: {tool} {args}")

    return CancelSession(), calls


@pytest.mark.parametrize("llm_on", [False, True])
def test_two_turn_cancel_my_order_then_invalid_ord_id(monkeypatch, llm_on):
    fake, calls = _make_cancel_session({1: {"order_id": 1, "status": "PLACED", "total": 343}})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    async def should_not_call_llm(*_args, **_kwargs):
        raise AssertionError("LLM must not be called when asking/awaiting order ID for cancellation")

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: llm_on)
    if llm_on:
        monkeypatch.setattr(agent, "_post_llm_with_retry", should_not_call_llm)
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MODEL", "test-model")

    state = {"pending": {"confirmation_id": "cid-keep", "needs_large_confirmation": False, "total": 200}}
    r1, t1 = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "cancel my order"}], state))
    assert "order number" in r1.lower()
    assert state.get("awaiting_order_id") == "cancel"
    assert state["pending"]["confirmation_id"] == "cid-keep"
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order") for t in t1)

    r2, t2 = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "cancel my order"}, {"role": "user", "content": "ORD-99999"}],
            state,
        )
    )
    assert ("cancel_order", {"order_id": 99999}) in calls
    assert "awaiting_order_id" not in state
    assert state["pending"]["confirmation_id"] == "cid-keep"
    assert "order not found" in r2.lower()
    assert "ORD-99999" in r2
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order", "search_restaurants") for t in t2)


@pytest.mark.parametrize("raw_id", ["ORD-1", "#1", "1", "order 1"])
def test_two_turn_cancel_valid_order_id_formats(monkeypatch, raw_id):
    fake, calls = _make_cancel_session({1: {"order_id": 1, "status": "PLACED", "total": 343}})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "cancel my order"}], state))
    reply, trace = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "cancel my order"}, {"role": "user", "content": raw_id}],
            state,
        )
    )
    assert calls == [("cancel_order", {"order_id": 1})]
    assert "Order #1" in reply
    assert "CANCELLED" in reply
    assert "awaiting_order_id" not in state
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order") for t in trace)


def test_two_turn_cancel_too_late_order(monkeypatch):
    fake, calls = _make_cancel_session(
        {2: {"order_id": 2, "status": "PREPARING", "total": 500}},
        late_ids={2},
    )

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {"pending": {"confirmation_id": "cid-stay", "needs_large_confirmation": False, "total": 150}}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "cancel my order"}], state))
    reply, trace = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "cancel my order"}, {"role": "user", "content": "ORD-2"}],
            state,
        )
    )
    assert ("cancel_order", {"order_id": 2}) in calls
    assert "too late to cancel" in reply.lower()
    assert state["pending"]["confirmation_id"] == "cid-stay"
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order") for t in trace)


def test_single_turn_cancel_ord_99999_and_malformed_follow_up(monkeypatch):
    fake, calls = _make_cancel_session({})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    r_single, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "cancel ORD-99999"}], {}))
    assert ("cancel_order", {"order_id": 99999}) in calls
    assert "order not found" in r_single.lower()
    assert "ORD-99999" in r_single

    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "cancel my order"}], state))
    r_bad, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "ORD-ABC"}], state))
    assert "order not found" in r_bad.lower()
    assert state["awaiting_order_id"] == "cancel"


def test_core_cancel_order_returns_not_found_for_99999_in_isolated_schema(monkeypatch):
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_cancel_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    reset_engine_cache()
    try:
        u = core.auth(core.signup("cancel@test.com", "pw", {"diet": "veg", "city": "Bengaluru", "allergens": []}))
        with pytest.raises(core.NotFound, match="order not found"):
            core.cancel_order(u, 99999)
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
