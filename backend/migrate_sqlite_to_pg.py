"""Idempotent migration script: transfer legacy SQLite data (twiggy.db) into PostgreSQL.

Usage (from backend/):
    python migrate_sqlite_to_pg.py
    python migrate_sqlite_to_pg.py --sqlite ../twiggy.db
"""
import argparse
import json
import os
import sqlite3
from pathlib import Path

from sqlalchemy import select, text

from twiggy import core
from twiggy.config import ALIASES, ROOT, STATUSES, get_sim_step_seconds
from twiggy.database import init_db, session_scope
from twiggy.models import (
    AuthToken,
    Cart,
    CartItem,
    Dish,
    LargeOrderAck,
    Order,
    OrderItem,
    OrderPreview,
    OrderTracking,
    Restaurant,
    User,
)


def _reset_sequences(session) -> None:
    for table in ("users", "carts", "cart_items", "orders", "order_items", "order_tracking"):
        session.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                f"COALESCE((SELECT MAX(id) FROM {table}), 1), "
                f"(SELECT COUNT(*) > 0 FROM {table}))"
            )
        )


def migrate(sqlite_path: Path) -> dict[str, int]:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")

    # Ensure PostgreSQL tables and restaurant/dish catalog exist first.
    init_db(seed=True)

    sq = sqlite3.connect(str(sqlite_path))
    sq.row_factory = sqlite3.Row
    stats = {
        "users_migrated": 0,
        "users_skipped": 0,
        "tokens_migrated": 0,
        "carts_migrated": 0,
        "cart_items_migrated": 0,
        "previews_migrated": 0,
        "large_ack_migrated": 0,
        "orders_migrated": 0,
        "orders_skipped": 0,
        "order_items_migrated": 0,
        "tracking_events_migrated": 0,
    }

    try:
        tables = {
            r["name"]
            for r in sq.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        with session_scope(seed=True) as session:
            dish_map = {
                d.id: d for d in session.execute(select(Dish)).scalars().all()
            }
            rest_map = {
                r.id: r for r in session.execute(select(Restaurant)).scalars().all()
            }
            user_id_map: dict[int, int] = {}

            # 1. Users + Carts + Cart Items
            if "users" in tables:
                for row in sq.execute("SELECT * FROM users ORDER BY id").fetchall():
                    email = row["email"].strip().lower()
                    existing_user = session.execute(select(User).where(User.email == email)).scalar_one_or_none()
                    if existing_user:
                        user_id_map[row["id"]] = existing_user.id
                        stats["users_skipped"] += 1
                        continue

                    profile = json.loads(row["profile"] or "{}")
                    allergens = [
                        ALIASES.get(a.strip().lower(), a.strip().lower())
                        for a in profile.get("allergens", [])
                        if isinstance(a, str) and a.strip()
                    ]
                    user = User(
                        id=row["id"],
                        email=email,
                        password_hash=row["pw"],
                        diet=profile.get("diet", "veg"),
                        city=profile.get("city", "Chennai"),
                        allergens=allergens,
                        budget=int(profile.get("budget") or 500),
                        address=str(profile.get("address") or ""),
                        lat=profile.get("lat"),
                        lng=profile.get("lng"),
                    )
                    session.add(user)
                    session.flush()
                    user_id_map[row["id"]] = user.id
                    stats["users_migrated"] += 1

                    # Create cart and populate cart_items from legacy JSON column
                    raw_cart = json.loads(row["cart"] or "{}")
                    cart_restaurant_id = None
                    valid_items: list[tuple[str, int]] = []
                    for did, qty in raw_cart.items():
                        d = dish_map.get(did)
                        if d and int(qty) >= 1:
                            valid_items.append((did, min(int(qty), 50)))
                            cart_restaurant_id = d.restaurant_id
                    cart = Cart(user_id=user.id, restaurant_id=cart_restaurant_id)
                    session.add(cart)
                    session.flush()
                    stats["carts_migrated"] += 1
                    for did, qty in valid_items:
                        session.add(CartItem(cart_id=cart.id, dish_id=did, quantity=qty))
                        stats["cart_items_migrated"] += 1

            # 2. Auth Tokens
            if "tokens" in tables:
                for row in sq.execute("SELECT * FROM tokens").fetchall():
                    target_uid = user_id_map.get(row["user_id"])
                    if not target_uid:
                        continue
                    if session.get(AuthToken, row["hash"]) is None:
                        session.add(AuthToken(hash=row["hash"], user_id=target_uid))
                        stats["tokens_migrated"] += 1

            # 3. Previews
            if "previews" in tables:
                for row in sq.execute("SELECT * FROM previews").fetchall():
                    target_uid = user_id_map.get(row["user_id"])
                    if not target_uid:
                        continue
                    if session.get(OrderPreview, row["id"]) is None:
                        snap = json.loads(row["cart"] or "{}")
                        ordered, digest = core._canonical_cart(snap)
                        session.add(
                            OrderPreview(
                                id=row["id"],
                                user_id=target_uid,
                                cart_snapshot=ordered,
                                cart_hash=digest,
                                expires_at=float(row["expires"]),
                            )
                        )
                        stats["previews_migrated"] += 1

            # 4. Large Order Ack
            if "large_ack" in tables:
                for row in sq.execute("SELECT * FROM large_ack").fetchall():
                    target_uid = user_id_map.get(row["user_id"])
                    if not target_uid:
                        continue
                    if session.get(LargeOrderAck, target_uid) is None:
                        snap = json.loads(row["cart"] or "{}")
                        _, digest = core._canonical_cart(snap)
                        session.add(LargeOrderAck(user_id=target_uid, cart_hash=digest))
                        stats["large_ack_migrated"] += 1

            # 5. Orders + Order Items + Order Tracking
            if "orders" in tables:
                for row in sq.execute("SELECT * FROM orders ORDER BY id").fetchall():
                    target_uid = user_id_map.get(row["user_id"])
                    if not target_uid:
                        continue
                    if session.get(Order, row["id"]) is not None:
                        stats["orders_skipped"] += 1
                        continue

                    raw_cart = json.loads(row["cart"] or "{}")
                    items_info = []
                    restaurant_id = None
                    for did, qty in raw_cart.items():
                        d = dish_map.get(did)
                        if not d:
                            continue
                        restaurant_id = d.restaurant_id
                        q = max(1, int(qty))
                        items_info.append((d, q))
                    if not restaurant_id or not items_info:
                        stats["orders_skipped"] += 1
                        continue

                    cancelled = bool(row["cancelled"])
                    placed_at = float(row["placed"])
                    target_status = "CANCELLED" if cancelled else STATUSES[min(
                        int(max(0.0, core.time.time() - placed_at) / get_sim_step_seconds()),
                        len(STATUSES) - 1,
                    )]
                    user_obj = session.get(User, target_uid)
                    rest_obj = rest_map[restaurant_id]
                    eta_val = max(
                        core.eta_for(
                            {"city": user_obj.city, "lat": user_obj.lat, "lng": user_obj.lng},
                            rest_obj,
                            d,
                        )
                        for d, _ in items_info
                    )

                    order = Order(
                        id=row["id"],
                        user_id=target_uid,
                        restaurant_id=restaurant_id,
                        total=int(row["total"]),
                        status=target_status,
                        delivery_address=user_obj.address if user_obj else "",
                        eta_minutes=eta_val,
                        placed_at=placed_at,
                        cancelled=cancelled,
                    )
                    session.add(order)
                    session.flush()
                    stats["orders_migrated"] += 1

                    for d, q in items_info:
                        session.add(
                            OrderItem(
                                order_id=order.id,
                                dish_id=d.id,
                                dish_name=d.name,
                                unit_price=d.price,
                                quantity=q,
                                line_total=d.price * q,
                            )
                        )
                        stats["order_items_migrated"] += 1

                    session.add(OrderTracking(order_id=order.id, status="PLACED", note="Migrated from legacy SQLite order."))
                    stats["tracking_events_migrated"] += 1
                    if target_status == "CANCELLED":
                        session.add(OrderTracking(order_id=order.id, status="CANCELLED", note=core.STAGE_NOTES["CANCELLED"]))
                        stats["tracking_events_migrated"] += 1
                    elif target_status != "PLACED":
                        end_idx = STATUSES.index(target_status)
                        for st in STATUSES[1 : end_idx + 1]:
                            session.add(OrderTracking(order_id=order.id, status=st, note=core.STAGE_NOTES[st]))
                            stats["tracking_events_migrated"] += 1

            session.flush()
            _reset_sequences(session)
    finally:
        sq.close()

    return stats


def main() -> None:
    default_sqlite = os.getenv("SQLITE_LEGACY_PATH", str(ROOT.parent / "twiggy.db"))
    parser = argparse.ArgumentParser(description="Migrate legacy SQLite twiggy.db into PostgreSQL.")
    parser.add_argument("--sqlite", default=default_sqlite, help="Path to SQLite database file")
    args = parser.parse_args()

    sqlite_path = Path(args.sqlite)
    if not sqlite_path.is_absolute():
        sqlite_path = (ROOT / sqlite_path).resolve()

    stats = migrate(sqlite_path)
    print(f"Migration complete from {sqlite_path}:")
    for k, v in stats.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
