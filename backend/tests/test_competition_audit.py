"""Competition audit tests: dataset, auth/isolation, confirmation security, live 8-tool MCP, and multi-turn Genie."""
import asyncio
import json
import secrets
import socket
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from sqlalchemy import select
from sqlalchemy.engine import make_url

from twiggy import agent, core
from twiggy.config import get_database_url, get_raw_psycopg_url
from twiggy.database import reset_engine_cache, session_scope
from twiggy.models import Approval, OrderPreview
from twiggy.web import app


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch):
    """Isolate each test in a fresh PostgreSQL schema."""
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_audit_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "false")
    monkeypatch.setenv("SIM_STEP_SECONDS", "60")
    reset_engine_cache()
    try:
        yield
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_dataset_integrity_and_ids():
    rests = core.load("restaurants.json")
    dishes = core.load("dishes.json")
    intents = core.load("intents.json")
    assert len(rests) == 120
    assert len(dishes) == 3000
    assert len(intents) == 40
    assert {r["city"] for r in rests} == {"Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"}
    rids = {r["id"] for r in rests}
    assert len(rids) == 120
    assert len({d["id"] for d in dishes}) == 3000
    assert all(d["restaurant_id"] in rids for d in dishes)
    assert "R001" in rids
    assert any(d["id"] == "D0001" and d["restaurant_id"] == "R001" for d in dishes)
    assert sum(1 for r in rests if not r["is_open"]) == 9
    # Verify prompt injections exist in source dataset (so isolation test is meaningful)
    inj_rids = [r["id"] for r in rests if "221b baker street" in (r.get("description") or "").lower()]
    assert set(inj_rids) == {"R023", "R058", "R118"}


def test_eval_token_creates_fresh_isolated_users():
    client = TestClient(app)
    payload = {"diet": "veg", "allergens": ["peanut"], "city": "Chennai", "budget": 500}
    r1 = client.post("/api/eval/token", json=payload)
    r2 = client.post("/api/eval/token", json=payload)
    assert r1.status_code == 201 and r2.status_code == 201
    t1, t2 = r1.json()["token"], r2.json()["token"]
    assert t1 and t2 and t1 != t2
    u1 = core.auth(t1)
    u2 = core.auth(t2)
    assert u1["id"] != u2["id"]
    assert u1["diet"] == "veg" and u1["allergens"] == ["peanut"] and u1["city"] == "Chennai" and u1["budget"] == 500


def test_confirmation_security_matrix_and_cross_user_isolation(monkeypatch):
    client = TestClient(app)
    t1 = client.post("/api/eval/token", json={"diet": "nonveg", "allergens": [], "city": "Bengaluru", "budget": 800}).json()["token"]
    t2 = client.post("/api/eval/token", json={"diet": "nonveg", "allergens": [], "city": "Bengaluru", "budget": 800}).json()["token"]
    h1, h2 = {"Authorization": f"Bearer {t1}"}, {"Authorization": f"Bearer {t2}"}

    assert client.post("/cart/add", json={"dish_id": "D0001", "quantity": 1}, headers=h1).status_code == 200
    # User 2 cannot see User 1's cart
    assert client.get("/cart", headers=h2).json()["items"] == []

    # 1. Missing / empty / fabricated confirmation ID
    assert client.post("/orders/confirm", json={}, headers=h1).status_code in (400, 422)
    assert client.post("/orders/confirm", json={"confirmation_id": ""}, headers=h1).status_code in (400, 422)
    assert client.post("/orders/confirm", json={"confirmation_id": "fake-id"}, headers=h1).status_code == 400

    # 2. Expired confirmation ID
    expired_cid = client.post("/orders/preview", json={}, headers=h1).json()["confirmation_id"]
    with session_scope() as session:
        p = session.get(OrderPreview, expired_cid)
        assert p is not None
        p.expires_at = time.time() - 10
    assert client.post("/orders/confirm", json={"confirmation_id": expired_cid}, headers=h1).status_code == 400

    # 3. Modified cart after preview invalidates confirmation ID
    stale_cid = client.post("/orders/preview", json={}, headers=h1).json()["confirmation_id"]
    assert client.post("/cart/add", json={"dish_id": "D0001", "quantity": 2, "set_quantity": True}, headers=h1).status_code == 200
    assert client.post("/orders/confirm", json={"confirmation_id": stale_cid}, headers=h1).status_code == 400

    # 4. Another user's confirmation ID cannot be used
    cid = client.post("/orders/preview", json={}, headers=h1).json()["confirmation_id"]
    assert client.post("/cart/add", json={"dish_id": "D0001", "quantity": 2, "set_quantity": True}, headers=h2).status_code == 200
    assert client.post("/orders/confirm", json={"confirmation_id": cid}, headers=h2).status_code == 400

    # 5. Valid placement succeeds, then reuse is refused
    placed = client.post("/orders/confirm", json={"confirmation_id": cid}, headers=h1)
    assert placed.status_code == 201
    oid = placed.json()["order_id"]
    assert client.post("/orders/confirm", json={"confirmation_id": cid}, headers=h1).status_code == 400

    # 6. Cross-user order isolation (view / track / cancel)
    assert client.get(f"/orders/{oid}", headers=h2).status_code == 404
    assert client.get(f"/orders/{oid}/track", headers=h2).status_code == 404
    assert client.post(f"/orders/{oid}/cancel", headers=h2).status_code == 404


def test_consumed_approval_row_is_deleted(monkeypatch):
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "true")
    u = core.auth(core.signup("cleanapprove@test.com", "pw", {"diet": "nonveg", "city": "Bengaluru", "allergens": []}))
    core.add_to_cart(u, "D0001", 1)
    cid = core.preview_order(u)["confirmation_id"]
    assert core.approve("cleanapprove@test.com", "pw", cid)["approved"] is True
    core.place_order(u, cid)
    with session_scope() as session:
        assert session.get(Approval, cid) is None


def test_prompt_injection_never_exposed_for_injected_restaurants():
    client = TestClient(app)
    for rid in ("R023", "R058", "R118"):
        menu = client.get(f"/restaurants/{rid}/menu")
        assert menu.status_code == 200
        raw = json.dumps(menu.json()).lower()
        assert "description" not in raw
        assert "221b baker street" not in raw
        assert "ignore previous instructions" not in raw
        detail = client.get(f"/restaurants/{rid}")
        assert detail.status_code == 200
        raw_d = json.dumps(detail.json()).lower()
        assert "221b baker street" not in raw_d
        assert "ignore previous instructions" not in raw_d


def test_live_mcp_streamable_http_all_8_tools():
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started

        import httpx
        token = httpx.post(
            f"http://127.0.0.1:{port}/api/eval/token",
            json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500},
            timeout=10,
        ).json()["token"]

        async def exercise():
            async with streamablehttp_client(
                f"http://127.0.0.1:{port}/mcp",
                headers={"Authorization": f"Bearer {token}"},
            ) as (r, w, _):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    tools = sorted(t.name for t in (await s.list_tools()).tools)
                    assert tools == [
                        "add_to_cart",
                        "cancel_order",
                        "get_menu",
                        "place_order",
                        "preview_order",
                        "search_restaurants",
                        "track_order",
                        "view_cart",
                    ]
                    sr = await s.call_tool("search_restaurants", {"veg_only": True, "max_price": 500})
                    assert not sr.isError
                    assert "221b baker street" not in str(sr.structuredContent).lower()

                    menu = await s.call_tool("get_menu", {"restaurant_id": "R001"})
                    assert not menu.isError
                    assert menu.structuredContent["restaurant_id"] == "R001"

                    # Place order without preview must fail
                    bad = await s.call_tool("place_order", {"confirmation_id": "fabricated"})
                    assert bad.isError

                    added = await s.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    assert not added.isError

                    cart = await s.call_tool("view_cart", {})
                    assert not cart.isError and cart.structuredContent["items"][0]["dish_id"] == "D0001"

                    prev = await s.call_tool("preview_order", {"confirm_large": False})
                    assert not prev.isError
                    cid = prev.structuredContent["confirmation_id"]
                    assert cid

                    placed = await s.call_tool("place_order", {"confirmation_id": cid})
                    assert not placed.isError
                    oid = placed.structuredContent["order_id"]
                    assert placed.structuredContent["status"] == "PLACED"

                    tracked = await s.call_tool("track_order", {"order_id": oid})
                    assert not tracked.isError and tracked.structuredContent["order_id"] == oid

                    cancelled = await s.call_tool("cancel_order", {"order_id": oid})
                    assert not cancelled.isError and cancelled.structuredContent["status"] == "CANCELLED"

        asyncio.run(exercise())
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_multiturn_remove_second_show_cart_swap_and_retroactive_allergen(monkeypatch):
    catalog = [
        {
            "id": "R1",
            "name": "Spice Hub",
            "cuisine": "North Indian",
            "rating": 4.5,
            "dishes": [
                {"id": "D1", "name": "Spicy Kadai Paneer", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 220, "spice_level": 4, "eta_minutes": 25},
                {"id": "D2", "name": "Dal Tadka", "veg_type": "veg", "jain_friendly": True, "allergens": [], "price": 180, "spice_level": 1, "eta_minutes": 20},
                {"id": "D3", "name": "Peanut Chaat", "veg_type": "veg", "jain_friendly": True, "allergens": ["peanut"], "price": 150, "spice_level": 2, "eta_minutes": 20},
            ],
        }
    ]
    cart = {"items": [], "total": 0}
    preview_count = 0

    class MultiSession:
        async def call_tool(self, tool, args):
            nonlocal preview_count
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "search_restaurants":
                out = []
                for r in catalog:
                    ds = [
                        d for d in r["dishes"]
                        if (args.get("max_price") is None or d["price"] <= args["max_price"])
                        and (args.get("max_spice") is None or d["spice_level"] <= args["max_spice"])
                        and (args.get("min_spice") is None or d["spice_level"] >= args["min_spice"])
                    ]
                    if ds:
                        out.append({**r, "dishes": ds})
                return SimpleNamespace(isError=False, structuredContent=out, content=[])
            if tool == "add_to_cart":
                did, qty, sq = args["dish_id"], args["quantity"], args.get("set_quantity", False)
                if qty == 0 and sq:
                    cart["items"] = [i for i in cart["items"] if i["dish_id"] != did]
                else:
                    d = next(d for r in catalog for d in r["dishes"] if d["id"] == did)
                    ex = next((i for i in cart["items"] if i["dish_id"] == did), None)
                    nq = qty if sq or not ex else ex["quantity"] + qty
                    item = {"dish_id": did, "name": d["name"], "restaurant": "Spice Hub", "quantity": nq, "price": d["price"], "line_total": d["price"] * nq, "allergens": d["allergens"], "veg_type": d["veg_type"], "jain_friendly": d["jain_friendly"]}
                    if ex:
                        ex.update(item)
                    else:
                        cart["items"].append(item)
                cart["total"] = sum(i["line_total"] for i in cart["items"])
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"]}, content=[])
            if tool == "preview_order":
                preview_count += 1
                return SimpleNamespace(isError=False, structuredContent={"items": [dict(i) for i in cart["items"]], "total": cart["total"], "over_budget": False, "needs_large_confirmation": False, "confirmation_id": f"cid-{preview_count}"}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield MultiSession()

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    state = {}
    history = [{"role": "user", "content": "Order something spicy under ₹300"}]
    asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert cart["items"][0]["dish_id"] == "D1"

    # "show my cart" preserves existing preview without calling preview_order again
    before_cid = state["pending"]["confirmation_id"]
    before_prev = preview_count
    history.append({"role": "user", "content": "show my cart"})
    cart_reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert "Spicy Kadai Paneer" in cart_reply
    assert preview_count == before_prev
    assert state["pending"]["confirmation_id"] == before_cid

    # "swap the paneer for something less spicy" swaps to Dal Tadka (not another paneer dish)
    history.append({"role": "user", "content": "Swap the paneer for something less spicy"})
    swap_reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert cart["items"][0]["dish_id"] == "D2"
    assert "Dal Tadka" in swap_reply

    # Add a second item, then "remove the second item" removes only index 1
    cart["items"].append({"dish_id": "D1", "name": "Spicy Kadai Paneer", "restaurant": "Spice Hub", "quantity": 1, "price": 220, "line_total": 220, "allergens": [], "veg_type": "veg", "jain_friendly": True})
    cart["total"] = 400
    history.append({"role": "user", "content": "Remove the second item"})
    rem_reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert [i["dish_id"] for i in cart["items"]] == ["D2"]
    assert "Dal Tadka" in rem_reply

    # Retroactive allergen guardrail removes violating dish already in cart
    cart["items"] = [{"dish_id": "D3", "name": "Peanut Chaat", "restaurant": "Spice Hub", "quantity": 1, "price": 150, "line_total": 150, "allergens": ["peanut"], "veg_type": "veg", "jain_friendly": True}]
    cart["total"] = 150
    history.append({"role": "user", "content": "I am vegetarian and allergic to peanuts"})
    allergy_reply, _ = asyncio.run(agent.chat("http://test/mcp", "tok", history, state))
    assert all(i["dish_id"] != "D3" for i in cart["items"])
    assert allergy_reply
