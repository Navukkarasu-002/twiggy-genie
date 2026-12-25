"""End-to-end REST API, error handling, CORS, Swagger, and SQLite migration tests."""
import secrets
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

from migrate_sqlite_to_pg import migrate
from twiggy import core
from twiggy.config import get_database_url, get_raw_psycopg_url
from twiggy.database import reset_engine_cache
from twiggy.web import app


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch):
    """Run every test in its own isolated PostgreSQL schema."""
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_api_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")

    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    monkeypatch.setenv("SIM_STEP_SECONDS", "60")
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "false")
    reset_engine_cache()
    try:
        yield
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def signup_headers(client: TestClient, email="apiuser@test.com", diet="veg", city="Chennai", allergens=None):
    res = client.post(
        "/auth/signup",
        json={
            "email": email,
            "password": "StrongPassword123",
            "profile": {
                "diet": diet,
                "city": city,
                "allergens": allergens or [],
                "budget": 600,
                "address": "12 Anna Salai, Chennai",
            },
        },
    )
    assert res.status_code == 201, res.text
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_full_rest_api_flow_and_swagger():
    client = TestClient(app)

    # 1. Health & Swagger UI
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["database"] == "postgresql"
    assert h.json()["driver"] == "psycopg3"
    assert h.json()["counts"]["restaurants"] == 120
    assert h.json()["counts"]["dishes"] == 3000

    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    for path in (
        "/restaurants",
        "/restaurants/{restaurant_id}",
        "/restaurants/{restaurant_id}/menu",
        "/dishes",
        "/cart/add",
        "/cart",
        "/orders/preview",
        "/orders/confirm",
        "/orders/{order_id}",
        "/orders/{order_id}/track",
        "/orders/{order_id}/cancel",
    ):
        assert path in schema["paths"], f"Missing OpenAPI route: {path}"

    # 2. CORS preflight
    cors = client.options(
        "/restaurants",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert cors.headers.get("access-control-allow-origin") == "http://localhost:3000"

    # 3. Signup + Login
    headers = signup_headers(client)
    login = client.post("/auth/login", json={"email": "apiuser@test.com", "password": "StrongPassword123"})
    assert login.status_code == 200 and login.json()["token"]

    # 4. GET /restaurants, /restaurants/{id}, /restaurants/{id}/menu, /dishes
    rests = client.get("/restaurants?city=Chennai&open_only=true", headers=headers)
    assert rests.status_code == 200
    rest_list = rests.json()
    assert len(rest_list) > 0
    rid = rest_list[0]["id"]

    detail = client.get(f"/restaurants/{rid}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["id"] == rid
    assert "description" not in detail.json()

    menu = client.get(f"/restaurants/{rid}/menu", headers=headers)
    assert menu.status_code == 200
    dishes = menu.json()["dishes"]
    assert len(dishes) > 0
    dish_id = dishes[0]["id"]

    search = client.get("/dishes?veg_only=true&max_price=500&limit=10", headers=headers)
    assert search.status_code == 200
    assert 0 < len(search.json()) <= 10
    assert all(d["veg_type"] == "veg" and d["price"] <= 500 for d in search.json())

    # 5. POST /cart/add & GET /cart
    add = client.post("/cart/add", json={"dish_id": dish_id, "quantity": 2}, headers=headers)
    assert add.status_code == 200
    assert add.json()["items"][0]["quantity"] == 2
    cart = client.get("/cart", headers=headers)
    assert cart.status_code == 200
    assert cart.json()["total"] == dishes[0]["price"] * 2

    # 6. POST /orders/preview & POST /orders/confirm
    preview = client.post("/orders/preview", json={"confirm_large": False}, headers=headers)
    assert preview.status_code == 200
    cid = preview.json()["confirmation_id"]
    assert cid

    confirm = client.post("/orders/confirm", json={"confirmation_id": cid}, headers=headers)
    assert confirm.status_code == 201
    oid = confirm.json()["order_id"]
    assert confirm.json()["status"] == "PLACED"

    # Cart cleared after order
    assert client.get("/cart", headers=headers).json()["items"] == []

    # 7. GET /orders/{id}, GET /orders/{id}/track, POST /orders/{id}/cancel
    order_detail = client.get(f"/orders/{oid}", headers=headers)
    assert order_detail.status_code == 200
    assert order_detail.json()["order_id"] == oid
    assert len(order_detail.json()["items"]) == 1
    assert order_detail.json()["delivery_address"] == "12 Anna Salai, Chennai"

    track = client.get(f"/orders/{oid}/track", headers=headers)
    assert track.status_code == 200
    assert track.json()["status"] == "PLACED"
    assert len(track.json()["tracking"]) >= 1

    cancel = client.post(f"/orders/{oid}/cancel", headers=headers)
    assert cancel.status_code == 200
    assert cancel.json()["status"] == "CANCELLED"


def test_invalid_requests_and_error_codes():
    client = TestClient(app)

    # Unauthorized cart/orders
    assert client.get("/cart").status_code == 401
    assert client.post("/cart/add", json={"dish_id": "D0001", "quantity": 1}).status_code == 401
    assert client.get("/orders/1").status_code == 401
    assert client.get("/cart", headers={"Authorization": "Bearer bad-token"}).status_code == 401

    # Not found resources
    assert client.get("/restaurants/NO_SUCH_REST").status_code == 404
    assert client.get("/restaurants/NO_SUCH_REST/menu").status_code == 404
    headers = signup_headers(client, email="err@test.com")
    assert client.get("/orders/999999", headers=headers).status_code == 404
    assert client.get("/orders/999999/track", headers=headers).status_code == 404
    assert client.post("/orders/999999/cancel", headers=headers).status_code == 404

    # Invalid payloads (Pydantic 422) & business rule refusals (400)
    assert client.post("/cart/add", json={"dish_id": "D0001", "quantity": 99}, headers=headers).status_code == 422
    assert client.post("/orders/preview", json={}, headers=headers).status_code == 400
    assert client.post("/orders/confirm", json={"confirmation_id": "fake"}, headers=headers).status_code == 400

    # Bad login
    assert client.post("/auth/login", json={"email": "err@test.com", "password": "wrong"}).status_code == 400


def test_database_error_returns_503_safely(monkeypatch):
    client = TestClient(app)
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://postgres:secret_pw@127.0.0.1:59999/missing")
    reset_engine_cache()
    res = client.get("/health")
    assert res.status_code == 503
    assert "secret_pw" not in res.text
    res2 = client.get("/restaurants")
    assert res2.status_code == 503
    assert "secret_pw" not in res2.text


def test_legacy_sqlite_migration_if_present():
    sqlite_file = Path(__file__).resolve().parent.parent.parent / "twiggy.db"
    if not sqlite_file.exists():
        pytest.skip("No legacy twiggy.db found")
    first = migrate(sqlite_file)
    assert first["users_migrated"] >= 1
    assert first["orders_migrated"] >= 1
    # Verify idempotency: running a second time skips already-migrated rows
    second = migrate(sqlite_file)
    assert second["users_migrated"] == 0
    assert second["orders_migrated"] == 0
    # Verify migrated user still exists in PostgreSQL
    assert core.db_health()["users"] >= first["users_migrated"]


def test_eval_token_exempt_from_approval_normal_user_blocked(monkeypatch):
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "true")
    client = TestClient(app)

    # Normal account cannot confirm without human approval
    norm_headers = signup_headers(client, email="needsapproval@test.com", city="Chennai")
    rests = client.get("/restaurants?city=Chennai&open_only=true", headers=norm_headers).json()
    dish_id = client.get(f"/restaurants/{rests[0]['id']}/menu", headers=norm_headers).json()["dishes"][0]["id"]
    assert client.post("/cart/add", json={"dish_id": dish_id, "quantity": 1}, headers=norm_headers).status_code == 200
    norm_cid = client.post("/orders/preview", json={}, headers=norm_headers).json()["confirmation_id"]
    blocked = client.post("/orders/confirm", json={"confirmation_id": norm_cid}, headers=norm_headers)
    assert blocked.status_code == 400
    assert "approval" in blocked.json()["detail"].lower()

    # After password-verified approval, normal account succeeds
    assert client.post(
        "/api/approval/approve",
        json={"email": "needsapproval@test.com", "password": "StrongPassword123", "confirmation_id": norm_cid},
    ).status_code == 200
    assert client.post("/orders/confirm", json={"confirmation_id": norm_cid}, headers=norm_headers).status_code == 201

    # /api/eval/token account skips password approval, but still requires a valid confirmation_id
    eval_tok = client.post("/api/eval/token", json={"diet": "veg", "city": "Chennai", "allergens": []}).json()["token"]
    eval_headers = {"Authorization": f"Bearer {eval_tok}"}
    assert client.post("/cart/add", json={"dish_id": dish_id, "quantity": 1}, headers=eval_headers).status_code == 200
    assert client.post("/orders/confirm", json={"confirmation_id": "invalid-cid"}, headers=eval_headers).status_code == 400
    eval_cid = client.post("/orders/preview", json={}, headers=eval_headers).json()["confirmation_id"]
    assert client.post("/orders/confirm", json={"confirmation_id": eval_cid}, headers=eval_headers).status_code == 201
