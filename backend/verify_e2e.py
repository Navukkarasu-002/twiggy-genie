"""Live end-to-end verification script for REST APIs, all 8 MCP tools, and Genie Yes/No flow.

Usage (with FastAPI running on http://localhost:8000):
    python verify_e2e.py
"""
import asyncio
import os
import secrets
import httpx

from twiggy.agent import call, chat, session

API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
MCP_URL = f"{API}/mcp"


async def verify_all() -> None:
    async with httpx.AsyncClient(base_url=API, timeout=30) as client:
        # 1. Health check
        h = await client.get("/health")
        assert h.status_code == 200, h.text
        print("[PASS] /health:", h.json())

        # 2. Signup unique test user
        email = f"e2e-{secrets.token_hex(4)}@test.com"
        sr = await client.post(
            "/auth/signup",
            json={
                "email": email,
                "password": "TestPassword123",
                "profile": {
                    "diet": "veg",
                    "city": "Chennai",
                    "allergens": ["peanut"],
                    "budget": 800,
                    "address": "10 Marina Beach Rd, Chennai",
                },
            },
        )
        assert sr.status_code == 201, sr.text
        token = sr.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        print(f"[PASS] /auth/signup created {email}")

        # 3. Verify all 8 MCP tools over live /mcp
        trace: list[dict] = []
        async with session(MCP_URL, token) as s:
            tools_resp = await s.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            expected = {
                "search_restaurants",
                "get_menu",
                "add_to_cart",
                "view_cart",
                "preview_order",
                "place_order",
                "track_order",
                "cancel_order",
            }
            assert expected.issubset(tool_names), f"Missing MCP tools: {expected - tool_names}"
            print(f"[PASS] MCP tools exposed ({len(tool_names)}): {sorted(tool_names)}")

            found = await call(s, trace, "search_restaurants", dish="biryani", veg_only=True)
            assert isinstance(found, list) and len(found) > 0, f"No restaurants found: {found}"
            rid = found[0]["id"]
            print(f"[PASS] MCP search_restaurants -> {rid} ({found[0]['name']})")

            menu = await call(s, trace, "get_menu", restaurant_id=rid)
            assert menu["restaurant_id"] == rid and len(menu["dishes"]) > 0
            did = menu["dishes"][0]["id"]
            print(f"[PASS] MCP get_menu -> {len(menu['dishes'])} safe dishes (picked {did})")

            added = await call(s, trace, "add_to_cart", dish_id=did, quantity=1)
            assert added["items"][0]["dish_id"] == did
            print(f"[PASS] MCP add_to_cart -> total ₹{added['total']}")

            viewed = await call(s, trace, "view_cart")
            assert viewed["total"] == added["total"]
            print(f"[PASS] MCP view_cart -> {len(viewed['items'])} item(s), ₹{viewed['total']}")

            prev = await call(s, trace, "preview_order")
            assert prev["confirmation_id"]
            print(f"[PASS] MCP preview_order -> confirmation_id issued")

            placed = await call(s, trace, "place_order", confirmation_id=prev["confirmation_id"])
            oid = placed["order_id"]
            assert placed["status"] == "PLACED"
            print(f"[PASS] MCP place_order -> order #{oid} ({placed['status']})")

            tracked = await call(s, trace, "track_order", order_id=oid)
            assert tracked["order_id"] == oid
            print(f"[PASS] MCP track_order -> order #{oid} ({tracked['status']})")

            cancelled = await call(s, trace, "cancel_order", order_id=oid)
            assert cancelled["status"] == "CANCELLED"
            print(f"[PASS] MCP cancel_order -> order #{oid} ({cancelled['status']})")

        # 4. Verify Genie AI agent Yes/No confirmation flow
        history: list[dict] = []
        state: dict = {}

        # Step A: ask for biryani -> preview generated, NO order placed
        history.append({"role": "user", "content": "veg biryani under 400"})
        reply1, tr1 = await chat(MCP_URL, token, history, state)
        history.append({"role": "assistant", "content": reply1})
        assert "pending" in state and "order_id" not in state, f"Unexpected state: {state} reply={reply1}"
        print(f"[PASS] Genie step 1 (preview, no order): {reply1.splitlines()[-1]}")

        # Step B: reply "no" -> order NOT placed, cart saved
        history.append({"role": "user", "content": "no"})
        reply2, tr2 = await chat(MCP_URL, token, history, state)
        history.append({"role": "assistant", "content": reply2})
        assert "order_id" not in state and "not placed" in reply2.lower(), reply2
        cart_after_no = (await client.get("/cart", headers=headers)).json()
        assert len(cart_after_no["items"]) > 0, "Cart should remain saved after 'no'"
        print(f"[PASS] Genie step 2 (declined with 'no'): {reply2}")

        # Step C: modify cart -> fresh preview generated
        history.append({"role": "user", "content": "make it two"})
        reply3, tr3 = await chat(MCP_URL, token, history, state)
        history.append({"role": "assistant", "content": reply3})
        assert "pending" in state and state["pending"]["items"][0]["quantity"] == 2, reply3
        print(f"[PASS] Genie step 3 (updated preview qty=2): total ₹{state['pending']['total']}")

        # Step D: reply "yes" -> order placed!
        history.append({"role": "user", "content": "yes"})
        reply4, tr4 = await chat(MCP_URL, token, history, state)
        history.append({"role": "assistant", "content": reply4})
        assert "order_id" in state and "PLACED" in reply4, reply4
        print(f"[PASS] Genie step 4 (confirmed with 'yes'): {reply4}")

        # Verify order persisted in PostgreSQL via REST
        od = (await client.get(f"/orders/{state['order_id']}", headers=headers)).json()
        assert od["items"][0]["quantity"] == 2 and od["status"] in ("PLACED", "ACCEPTED")
        print(f"[PASS] Persisted Genie order verified via GET /orders/{state['order_id']}")

        # Also test Swagger UI
        docs = await client.get("/docs")
        assert docs.status_code == 200
        print("[PASS] Swagger UI /docs reachable (HTTP 200)")

    print("\nALL E2E CHECKS PASSED.")


if __name__ == "__main__":
    asyncio.run(verify_all())
