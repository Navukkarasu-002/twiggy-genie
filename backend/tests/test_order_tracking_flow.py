"""Regression tests for multi-turn and single-turn order tracking flow."""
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


def _make_tracking_session(orders: dict[int, dict]):
    calls = []

    class TrackingSession:
        async def call_tool(self, tool, args):
            calls.append((tool, dict(args)))
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [], "total": 0}, content=[])
            if tool == "track_order":
                oid = args["order_id"]
                if oid not in orders:
                    return SimpleNamespace(
                        isError=True,
                        structuredContent=None,
                        content=[SimpleNamespace(text="Error executing tool track_order: order not found")],
                    )
                return SimpleNamespace(isError=False, structuredContent=dict(orders[oid]), content=[])
            raise AssertionError(f"Unexpected tool call: {tool} {args}")

    return TrackingSession(), calls


@pytest.mark.parametrize("llm_on", [False, True])
def test_two_turn_track_my_order_then_invalid_ord_id(monkeypatch, llm_on):
    fake, calls = _make_tracking_session({1: {"order_id": 1, "status": "PLACED", "total": 343}})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    async def should_not_call_llm(*_args, **_kwargs):
        raise AssertionError("LLM must not be called for awaiting order tracking ID")

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: llm_on)
    if llm_on:
        monkeypatch.setattr(agent, "_post_llm_with_retry", should_not_call_llm)

    state = {"pending": {"confirmation_id": "cid-keep", "needs_large_confirmation": False, "total": 200}}
    r1, t1 = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "track my order"}], state))
    assert "order number" in r1.lower()
    assert state["awaiting_order_id"] == "track"
    assert state["pending"]["confirmation_id"] == "cid-keep"
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order") for t in t1)

    r2, t2 = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "track my order"}, {"role": "user", "content": "ORD-99999"}],
            state,
        )
    )
    assert ("track_order", {"order_id": 99999}) in calls
    assert "awaiting_order_id" not in state
    assert state["pending"]["confirmation_id"] == "cid-keep"
    assert "order not found" in r2.lower()
    assert "ORD-99999" in r2
    assert "what are you in the mood for" not in r2.lower()
    assert not any(t["tool"] in ("add_to_cart", "preview_order", "place_order", "search_restaurants") for t in t2)


@pytest.mark.parametrize("raw_id", ["ORD-1", "#1", "1", "order 1"])
def test_two_turn_track_valid_order_id_formats(monkeypatch, raw_id):
    fake, calls = _make_tracking_session({1: {"order_id": 1, "status": "PLACED", "total": 343}})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "track my order"}], state))
    reply, _ = asyncio.run(
        agent.chat(
            "http://test/mcp",
            "tok",
            [{"role": "user", "content": "track my order"}, {"role": "user", "content": raw_id}],
            state,
        )
    )
    assert calls == [("track_order", {"order_id": 1})]
    assert "Order #1" in reply
    assert "PLACED" in reply
    assert "343" in reply
    assert "awaiting_order_id" not in state


def test_single_turn_track_ord_99999_and_malformed_follow_up(monkeypatch):
    fake, calls = _make_tracking_session({})

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield fake

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    r_single, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "track ORD-99999"}], {}))
    assert ("track_order", {"order_id": 99999}) in calls
    assert "order not found" in r_single.lower()
    assert "ORD-99999" in r_single

    state = {}
    asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "track my order"}], state))
    r_bad, _ = asyncio.run(agent.chat("http://test/mcp", "tok", [{"role": "user", "content": "ORD-ABC"}], state))
    assert "order not found" in r_bad.lower()
    assert state["awaiting_order_id"] == "track"


def test_core_track_order_returns_not_found_for_99999_in_isolated_schema(monkeypatch):
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_track_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    reset_engine_cache()
    try:
        u = core.auth(core.signup("track@test.com", "pw", {"diet": "veg", "city": "Bengaluru", "allergens": []}))
        with pytest.raises(core.NotFound, match="order not found"):
            core.track_order(u, 99999)
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
