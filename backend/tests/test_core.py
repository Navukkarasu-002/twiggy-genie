"""Core business-rule and PostgreSQL ORM tests."""
import os
import secrets

import psycopg
import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import make_url

from twiggy import core
from twiggy.config import get_database_url, get_raw_psycopg_url
from twiggy.database import reset_engine_cache, session_scope
from twiggy.models import Dish, Order, OrderItem, OrderTracking, Restaurant


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch):
    """Isolate every test inside a fresh temporary PostgreSQL schema."""
    base_sa = get_database_url()
    base_raw = get_raw_psycopg_url()
    schema = "test_" + secrets.token_hex(6)
    with psycopg.connect(base_raw, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")

    scoped_sa = make_url(base_sa).update_query_dict({"options": f"-c search_path={schema}"}).render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", scoped_sa)
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "false")
    reset_engine_cache()
    try:
        yield
    finally:
        reset_engine_cache()
        with psycopg.connect(base_raw, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def user(email="a@t.com", **p):
    return core.auth(core.signup(email, "pw", {"diet": "nonveg", "city": "Bengaluru", "allergens": [], **p}))


def pick(u, ok=True):
    with session_scope() as session:
        rows = session.execute(
            select(Dish, Restaurant)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.city == u["city"], Restaurant.is_open.is_(True))
        ).all()
        for d, _r in rows:
            if (core.violation(u, d) is None) == ok:
                return d.id
    raise AssertionError("No matching dish found")


def test_tables_created_and_catalog_seeded():
    counts = core.db_health()
    assert counts["restaurants"] == 120
    assert counts["dishes"] == 3000
    expected_tables = {
        "users", "tokens", "restaurants", "dishes",
        "carts", "cart_items", "previews", "large_ack",
        "orders", "order_items", "order_tracking",
    }
    with session_scope() as session:
        rows = session.execute(
            text("SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()")
        ).scalars().all()
    assert expected_tables.issubset(set(rows))


def test_allergen_and_diet_blocked():
    u = user(diet="jain", allergens=["peanuts"])
    with pytest.raises(core.Refused):
        core.add_to_cart(u, pick(u, ok=False))


def test_confirmation_required_single_use_and_cart_bound():
    u = user()
    d = pick(u)
    core.add_to_cart(u, d)
    with pytest.raises(core.Refused):
        core.place_order(u, "made-up")

    old = core.preview_order(u)["confirmation_id"]
    core.add_to_cart(u, d)
    with pytest.raises(core.Refused):
        core.place_order(u, old)

    cid = core.preview_order(u)["confirmation_id"]
    order = core.place_order(u, cid)
    assert order["status"] == "PLACED"

    # Verify normalized order_items and order_tracking rows were created
    with session_scope() as session:
        o = session.get(Order, order["order_id"])
        assert o is not None
        items = session.execute(select(OrderItem).where(OrderItem.order_id == o.id)).scalars().all()
        events = session.execute(select(OrderTracking).where(OrderTracking.order_id == o.id)).scalars().all()
        assert len(items) == 1
        assert items[0].quantity == 2
        assert len(events) == 1 and events[0].status == "PLACED"

    # Single-use token cannot be replayed
    with pytest.raises(core.Refused):
        core.place_order(u, cid)


def test_large_order_needs_second_call_and_isolation():
    u, other = user("a@t.com"), user("b@t.com")
    core.add_to_cart(u, pick(u), 50)
    first = core.preview_order(u, confirm_large=True)
    assert first["needs_large_confirmation"] is True
    assert first["confirmation_id"] is None

    second = core.preview_order(u, confirm_large=True)
    assert second["needs_large_confirmation"] is False
    cid = second["confirmation_id"]
    assert cid

    with pytest.raises(core.Refused):
        core.place_order(other, cid)


def test_closed_restaurant_and_single_restaurant_cart():
    with session_scope() as session:
        closed = session.execute(
            select(Dish, Restaurant)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(False))
        ).first()
    if closed:
        d, r = closed
        u = user(city=r.city)
        with pytest.raises(core.Refused, match="closed"):
            core.add_to_cart(u, d.id)

    # Single restaurant per cart
    u2 = user("single@t.com", city="Chennai")
    with session_scope() as session:
        rests = session.execute(
            select(Restaurant).where(Restaurant.city == "Chennai", Restaurant.is_open.is_(True)).limit(2)
        ).scalars().all()
        d1 = session.execute(select(Dish).where(Dish.restaurant_id == rests[0].id)).scalars().first()
        d2 = session.execute(select(Dish).where(Dish.restaurant_id == rests[1].id)).scalars().first()
    core.add_to_cart(u2, d1.id, 1)
    with pytest.raises(core.Refused, match="another restaurant"):
        core.add_to_cart(u2, d2.id, 1)


def test_restaurant_description_never_exposed():
    u = user()
    results = core.search_restaurants(u)
    assert results
    for r in results:
        assert "description" not in r
        for d in r["dishes"]:
            assert "description" not in d
    detail = core.get_restaurant(results[0]["id"], u=u)
    assert "description" not in detail


def test_sqlite_rejection():
    from twiggy.config import get_database_url

    old = os.environ["DATABASE_URL"]
    try:
        os.environ["DATABASE_URL"] = "sqlite:///twiggy.db"
        with pytest.raises(RuntimeError, match="SQLite"):
            get_database_url()
    finally:
        os.environ["DATABASE_URL"] = old


def test_order_track_and_cancel(monkeypatch):
    monkeypatch.setenv("SIM_STEP_SECONDS", "60")
    u = user()
    core.add_to_cart(u, pick(u), 1)
    cid = core.preview_order(u)["confirmation_id"]
    placed = core.place_order(u, cid)
    tracked = core.track_order(u, placed["order_id"])
    assert tracked["status"] == "PLACED"
    assert tracked["can_cancel"] is True
    assert len(tracked["tracking"]) == 1

    cancelled = core.cancel_order(u, placed["order_id"])
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["can_cancel"] is False
    assert cancelled["tracking"][-1]["status"] == "CANCELLED"

    with pytest.raises(core.Refused, match="already cancelled"):
        core.cancel_order(u, placed["order_id"])


def test_eval_account_skips_approval_but_needs_valid_confirmation_id(monkeypatch):
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "true")
    eval_u = user(email=f"eval-{secrets.token_hex(6)}@test")
    core.add_to_cart(eval_u, pick(eval_u), 1)
    with pytest.raises(core.Refused, match="confirmation id"):
        core.place_order(eval_u, "made-up-id")
    cid = core.preview_order(eval_u)["confirmation_id"]
    placed = core.place_order(eval_u, cid)
    assert placed["status"] == "PLACED"


def test_normal_account_requires_approval_when_enabled(monkeypatch):
    monkeypatch.setenv("REQUIRE_HUMAN_APPROVAL", "true")
    u = user(email="normal@test.com")
    core.add_to_cart(u, pick(u), 1)
    cid = core.preview_order(u)["confirmation_id"]
    with pytest.raises(core.Refused, match="approval"):
        core.place_order(u, cid)
    assert core.approve("normal@test.com", "pw", cid)["approved"] is True
    placed = core.place_order(u, cid)
    assert placed["status"] == "PLACED"
