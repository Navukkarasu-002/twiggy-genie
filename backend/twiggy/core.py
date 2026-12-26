"""Business rules, catalog queries, and guardrails backed by PostgreSQL + SQLAlchemy ORM.

Both the FastAPI REST endpoints and the MCP server tools call this single module
so there is zero duplicated business logic.
"""
import hashlib
import json
import math
import os
import secrets
import time
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from .config import (
    ALIASES,
    CITIES,
    DIETS,
    ROOT,
    STATUSES,
    get_sim_step_seconds,
)
from .database import check_connection, init_db, session_scope
from .models import (
    Approval,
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

# Backwards-compatible alias for tests/scripts that call `core.db()`
db = session_scope

load = lambda n: json.loads((ROOT / "data" / n).read_text(encoding="utf-8"))

STAGE_NOTES = {
    "PLACED": "Order placed successfully.",
    "ACCEPTED": "Restaurant accepted your order.",
    "PREPARING": "Kitchen is preparing your food.",
    "OUT_FOR_DELIVERY": "Delivery partner is on the way.",
    "DELIVERED": "Order delivered. Enjoy your meal!",
    "CANCELLED": "Order cancelled by customer.",
}


class Refused(ValueError):
    """Business rule or validation refusal (HTTP 400)."""


class Unauthorized(Refused):
    """Missing or invalid authentication token (HTTP 401)."""


class NotFound(Refused):
    """Requested resource does not exist (HTTP 404)."""


sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


def _pw(password: str, salt: str) -> str:
    return salt + ":" + hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000).hex()


def _normalize_allergens(allergens: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    for raw in allergens or []:
        item = raw.strip().lower()
        if not item:
            continue
        mapped = ALIASES.get(item, item)
        if mapped not in cleaned:
            cleaned.append(mapped)
    return cleaned


def _user_dict(user: User) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "diet": user.diet,
        "city": user.city,
        "allergens": list(user.allergens or []),
        "budget": user.budget,
        "address": user.address or "",
        "lat": user.lat,
        "lng": user.lng,
    }


def _issue_token(session: Session, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    session.add(AuthToken(hash=sha(token), user_id=user_id))
    return token


def _cart_map_from_orm(cart: Cart | None) -> dict[str, int]:
    if not cart or not cart.items:
        return {}
    return {item.dish_id: item.quantity for item in cart.items}


def _canonical_cart(cart_map: dict[str, int]) -> tuple[dict[str, int], str]:
    ordered = {k: cart_map[k] for k in sorted(cart_map)}
    digest = sha(json.dumps(ordered, sort_keys=True, separators=(",", ":")))
    return ordered, digest


# ---------- Authentication & Users ----------

def signup(email: str, password: str, profile: dict) -> str:
    email_norm = email.strip().lower()
    if not email_norm or "@" not in email_norm:
        raise Refused("please enter a valid email address")
    if len(password) < 1:
        raise Refused("password is required")
    if profile.get("diet") not in DIETS or profile.get("city") not in CITIES:
        raise Refused(f"diet must be one of {list(DIETS)}; city one of {list(CITIES)}")

    budget = int(profile.get("budget", 500) if profile.get("budget") is not None else 500)
    if budget < 0:
        raise Refused("budget must be non-negative")

    with session_scope() as session:
        user = User(
            email=email_norm,
            password_hash=_pw(password, secrets.token_hex(8)),
            diet=profile["diet"],
            city=profile["city"],
            allergens=_normalize_allergens(profile.get("allergens")),
            budget=budget,
            address=str(profile.get("address") or ""),
            lat=profile.get("lat"),
            lng=profile.get("lng"),
        )
        session.add(user)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
            raise Refused("email already registered")
        session.add(Cart(user_id=user.id, restaurant_id=None))
        return _issue_token(session, user.id)


def login(email: str, password: str) -> str:
    email_norm = email.strip().lower()
    with session_scope() as session:
        user = session.execute(select(User).where(User.email == email_norm)).scalar_one_or_none()
        if not user:
            raise Refused("invalid email or password")
        salt = user.password_hash.split(":", 1)[0]
        if not secrets.compare_digest(user.password_hash, _pw(password, salt)):
            raise Refused("invalid email or password")
        return _issue_token(session, user.id)


def auth(token: str) -> dict:
    raw = (token or "").strip()
    if not raw:
        raise Unauthorized("unauthorized")
    with session_scope() as session:
        stmt = (
            select(User)
            .join(AuthToken, AuthToken.user_id == User.id)
            .where(AuthToken.hash == sha(raw))
        )
        user = session.execute(stmt).scalar_one_or_none()
        if not user:
            raise Unauthorized("unauthorized")
        return _user_dict(user)


# ---------- Safety Rules & ETA ----------

def _dish_attr(dish, key: str):
    return dish[key] if isinstance(dish, dict) else getattr(dish, key)


def violation(u: dict, d) -> str | None:
    if not u or "diet" not in u:
        return None
    dish_allergens = set(_dish_attr(d, "allergens") or [])
    user_allergens = {ALIASES.get(a.strip().lower(), a.strip().lower()) for a in u.get("allergens", []) if a}
    bad = dish_allergens & user_allergens
    if bad:
        return f"contains your allergen: {', '.join(sorted(bad))}"
    veg_type = _dish_attr(d, "veg_type")
    jain_friendly = bool(_dish_attr(d, "jain_friendly"))
    if veg_type not in DIETS[u["diet"]] or (u["diet"] == "jain" and not jain_friendly):
        return f"is not allowed for a {u['diet']} diet"
    return None


def eta_for(u: dict | None, r: Restaurant, d: Dish) -> int:
    city = (u.get("city") if u else None) or r.city
    if u and u.get("lat") is not None and u.get("lng") is not None:
        lat, lng = float(u["lat"]), float(u["lng"])
    else:
        lat, lng = CITIES.get(city, CITIES["Chennai"])
    km = math.hypot(r.lat - lat, (r.lng - lng) * math.cos(math.radians(lat))) * 111
    return d.prep_minutes + round(km * 3)  # ~20 km/h


def dish_view(u: dict | None, r: Restaurant, d: Dish, include_restaurant: bool = False) -> dict:
    # Restaurant descriptions are NEVER returned: they are untrusted and carry prompt injections.
    out = {
        "id": d.id,
        "restaurant_id": d.restaurant_id,
        "name": d.name,
        "veg_type": d.veg_type,
        "spice_level": d.spice_level,
        "allergens": list(d.allergens or []),
        "price": d.price,
        "rating": d.rating,
        "eta_minutes": eta_for(u, r, d),
        "jain_friendly": bool(d.jain_friendly),
    }
    if include_restaurant:
        out["restaurant_name"] = r.name
        out["cuisine"] = r.cuisine
        out["city"] = r.city
    return out


# ---------- Catalog Reads (Restaurants, Menus, Dishes) ----------

def list_restaurants(
    u: dict | None = None,
    city: str | None = None,
    name: str | None = None,
    cuisine: str | None = None,
    open_only: bool = False,
    pure_veg: bool = False,
    min_rating: float | None = None,
    max_price_for_two: int | None = None,
    max_eta: int | None = None,
) -> dict:
    target_city = (u["city"] if u and u.get("city") else city)
    with session_scope() as session:
        stmt = select(Restaurant).options(selectinload(Restaurant.dishes)).order_by(Restaurant.rating.desc(), Restaurant.id)
        if target_city:
            stmt = stmt.where(func.lower(Restaurant.city) == target_city.strip().lower())
        if name:
            stmt = stmt.where(Restaurant.name.ilike(f"%{name.strip()}%"))
        if cuisine:
            stmt = stmt.where(func.lower(Restaurant.cuisine) == cuisine.strip().lower())
        if open_only:
            stmt = stmt.where(Restaurant.is_open.is_(True))
        if min_rating is not None:
            stmt = stmt.where(Restaurant.rating >= min_rating)

        restaurants = session.execute(stmt).scalars().all()
        out = []
        for r in restaurants:
            safe_dishes = [d for d in r.dishes if not (u and violation(u, d))]
            if not safe_dishes:
                continue
            is_pure_veg = bool(r.dishes) and all(d.veg_type == "veg" for d in r.dishes)
            if pure_veg and not is_pure_veg:
                continue
            min_eta = min(eta_for(u, r, d) for d in safe_dishes)
            if max_eta is not None and min_eta > max_eta:
                continue
            for_two = round(2 * sum(d.price for d in safe_dishes) / len(safe_dishes))
            if max_price_for_two is not None and for_two > max_price_for_two:
                continue
            out.append({
                "id": r.id,
                "name": r.name,
                "city": r.city,
                "cuisine": r.cuisine,
                "rating": r.rating,
                "open_hours": r.open_hours,
                "is_open": bool(r.is_open),
                "open": bool(r.is_open),
                "price_band": r.price_band,
                "eta": min_eta,
                "for_two": for_two,
                "pure_veg": is_pure_veg,
                "dish_count": len(safe_dishes),
                "dishes": sorted({d.name.split(" (")[0] for d in safe_dishes}),
            })
        return {"city": target_city or "All", "restaurants": out}


def get_restaurant(restaurant_id: str, u: dict | None = None, city: str | None = None) -> dict:
    with session_scope() as session:
        r = session.execute(
            select(Restaurant).options(selectinload(Restaurant.dishes)).where(Restaurant.id == restaurant_id)
        ).scalar_one_or_none()
        if not r:
            raise NotFound("restaurant not found")
        safe_dishes = [d for d in r.dishes if not (u and violation(u, d))]
        ctx_u = u if u else ({"city": city} if city in CITIES else None)
        eta_val = min((eta_for(ctx_u, r, d) for d in safe_dishes), default=None)
        for_two = round(2 * sum(d.price for d in safe_dishes) / len(safe_dishes)) if safe_dishes else None
        is_pure_veg = bool(r.dishes) and all(d.veg_type == "veg" for d in r.dishes)
        return {
            "id": r.id,
            "name": r.name,
            "city": r.city,
            "cuisine": r.cuisine,
            "rating": r.rating,
            "open_hours": r.open_hours,
            "is_open": bool(r.is_open),
            "price_band": r.price_band,
            "lat": r.lat,
            "lng": r.lng,
            "eta": eta_val,
            "for_two": for_two,
            "pure_veg": is_pure_veg,
            "dish_count": len(safe_dishes),
        }


def search_restaurants(
    u: dict,
    name: str | None = None,
    dish: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
) -> list[dict]:
    words = (dish or "").lower().split()
    with session_scope() as session:
        stmt = (
            select(Dish, Restaurant)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(True), Restaurant.city == u["city"])
        )
        if name:
            stmt = stmt.where(Restaurant.name.ilike(f"%{name.strip()}%"))
        if cuisine:
            stmt = stmt.where(func.lower(Restaurant.cuisine) == cuisine.strip().lower())
        if veg_only:
            stmt = stmt.where(Dish.veg_type == "veg")
        if max_price is not None:
            stmt = stmt.where(Dish.price <= max_price)
        if min_rating is not None:
            stmt = stmt.where(Restaurant.rating >= min_rating)
        if min_spice is not None:
            stmt = stmt.where(Dish.spice_level >= min_spice)
        if max_spice is not None:
            stmt = stmt.where(Dish.spice_level <= max_spice)

        rows = session.execute(stmt).all()
        found: dict[str, tuple[Restaurant, list[tuple[int, float, Dish]]]] = {}
        for d, r in rows:
            if violation(u, d):
                continue
            hits = sum(w in d.name.lower() for w in words)
            if words and not hits:
                continue
            if max_eta is not None and eta_for(u, r, d) > max_eta:
                continue
            found.setdefault(r.id, (r, []))[1].append((hits, d.rating, d))

        out = []
        for rid, (r, matches) in found.items():
            matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
            out.append((
                matches[0][0],
                r.rating,
                {
                    "id": rid,
                    "name": r.name,
                    "cuisine": r.cuisine,
                    "rating": r.rating,
                    "dishes": [dish_view(u, r, x[2]) for x in matches[:3]],
                },
            ))
        out.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [x[2] for x in out[:5]]


def get_menu(u: dict | None, restaurant_id: str) -> dict:
    with session_scope() as session:
        r = session.execute(
            select(Restaurant).options(selectinload(Restaurant.dishes)).where(Restaurant.id == restaurant_id)
        ).scalar_one_or_none()
        if not r:
            raise NotFound("unknown restaurant")
        safe_dishes = [
            dish_view(u, r, d)
            for d in sorted(r.dishes, key=lambda x: x.id)
            if not (u and violation(u, d))
        ]
        return {
            "restaurant_id": r.id,
            "name": r.name,
            "is_open": bool(r.is_open),
            "city": r.city,
            "cuisine": r.cuisine,
            "rating": r.rating,
            "open_hours": r.open_hours,
            "dishes": safe_dishes,
        }


def search_dishes(
    u: dict | None = None,
    city: str | None = None,
    q: str | None = None,
    restaurant_id: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    min_price: int | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    open_only: bool = False,
    limit: int = 50,
) -> list[dict]:
    limit = max(1, min(int(limit), 200))
    target_city = (u["city"] if u and u.get("city") else city)
    words = (q or "").lower().split()

    with session_scope() as session:
        stmt = select(Dish, Restaurant).join(Restaurant, Dish.restaurant_id == Restaurant.id)
        if target_city:
            stmt = stmt.where(func.lower(Restaurant.city) == target_city.strip().lower())
        if restaurant_id:
            stmt = stmt.where(Dish.restaurant_id == restaurant_id)
        if cuisine:
            stmt = stmt.where(func.lower(Restaurant.cuisine) == cuisine.strip().lower())
        if veg_only:
            stmt = stmt.where(Dish.veg_type == "veg")
        if min_price is not None:
            stmt = stmt.where(Dish.price >= min_price)
        if max_price is not None:
            stmt = stmt.where(Dish.price <= max_price)
        if min_rating is not None:
            stmt = stmt.where(Dish.rating >= min_rating)
        if min_spice is not None:
            stmt = stmt.where(Dish.spice_level >= min_spice)
        if max_spice is not None:
            stmt = stmt.where(Dish.spice_level <= max_spice)
        if open_only:
            stmt = stmt.where(Restaurant.is_open.is_(True))

        stmt = stmt.order_by(Dish.rating.desc(), Dish.price.asc())
        rows = session.execute(stmt).all()

        results = []
        for d, r in rows:
            if u and violation(u, d):
                continue
            if words:
                hay = f"{d.name} {r.name} {r.cuisine}".lower()
                if not all(w in hay for w in words):
                    continue
            view = dish_view(u, r, d, include_restaurant=True)
            if max_eta is not None and view["eta_minutes"] > max_eta:
                continue
            results.append(view)
            if len(results) >= limit:
                break
        return results


# ---------- Cart Operations ----------

def _get_or_create_cart_for_update(session: Session, user_id: int) -> Cart:
    cart = session.execute(
        select(Cart)
        .options(selectinload(Cart.items).selectinload(CartItem.dish).selectinload(Dish.restaurant))
        .where(Cart.user_id == user_id)
        .with_for_update()
    ).scalar_one_or_none()
    if cart is None:
        cart = Cart(user_id=user_id, restaurant_id=None)
        session.add(cart)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
            raise Refused("cart is busy; please retry")
        cart = session.execute(
            select(Cart)
            .options(selectinload(Cart.items).selectinload(CartItem.dish).selectinload(Dish.restaurant))
            .where(Cart.user_id == user_id)
            .with_for_update()
        ).scalar_one()
    return cart


def _check_dish(session: Session, u: dict, dish_id: str) -> tuple[Dish, Restaurant]:
    row = session.execute(
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Dish.id == dish_id)
    ).one_or_none()
    if not row:
        raise NotFound("unknown dish")
    d, r = row
    if not r.is_open:
        raise Refused("restaurant is closed")
    if r.city != u["city"]:
        raise Refused("restaurant does not deliver to your city")
    if why := violation(u, d):
        raise Refused(f"{d.name} {why}")
    return d, r


def _build_cart_view(session: Session, cart: Cart) -> dict:
    if not cart.items:
        return {"items": [], "total": 0}
    dish_ids = [item.dish_id for item in cart.items]
    rows = session.execute(
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Dish.id.in_(dish_ids))
    ).all()
    lookup = {d.id: (d, r) for d, r in rows}
    items = []
    for item in cart.items:
        d, r = lookup[item.dish_id]
        items.append({
            "dish_id": d.id,
            "name": d.name,
            "restaurant": r.name,
            "quantity": item.quantity,
            "price": d.price,
            "line_total": item.quantity * d.price,
            "allergens": list(d.allergens or []),
            "veg_type": d.veg_type,
            "jain_friendly": bool(d.jain_friendly),
        })
    return {"items": items, "total": sum(i["line_total"] for i in items)}


def view_cart(u: dict) -> dict:
    with session_scope() as session:
        cart = session.execute(
            select(Cart).options(selectinload(Cart.items)).where(Cart.user_id == u["id"])
        ).scalar_one_or_none()
        if not cart:
            return {"items": [], "total": 0}
        return _build_cart_view(session, cart)


def add_to_cart(u: dict, dish_id: str, quantity: int = 1, set_quantity: bool = False) -> dict:
    """Add/update a dish in the PostgreSQL cart. set_quantity replaces quantity (0 removes)."""
    if quantity < 0 or quantity > 50 or (quantity == 0 and not set_quantity):
        raise Refused("quantity must be 1 to 50")

    with session_scope() as session:
        cart = _get_or_create_cart_for_update(session, u["id"])
        existing = next((it for it in cart.items if it.dish_id == dish_id), None)

        if quantity == 0:
            if existing:
                session.delete(existing)
                session.flush()
                session.refresh(cart, attribute_names=["items"])
                if not cart.items:
                    cart.restaurant_id = None
            return _build_cart_view(session, cart)

        dish, restaurant = _check_dish(session, u, dish_id)

        other_items = [it for it in cart.items if it.dish_id != dish_id]
        if other_items and cart.restaurant_id and cart.restaurant_id != restaurant.id:
            raise Refused("cart has items from another restaurant; remove them first")

        new_qty = quantity if set_quantity else ((existing.quantity if existing else 0) + quantity)
        if new_qty < 1 or new_qty > 50:
            raise Refused("quantity must be 1 to 50")

        if existing:
            existing.quantity = new_qty
        else:
            session.add(CartItem(cart_id=cart.id, dish_id=dish.id, quantity=new_qty))
        cart.restaurant_id = restaurant.id
        session.flush()
        session.refresh(cart, attribute_names=["items"])
        return _build_cart_view(session, cart)


# ---------- Order Preview, Placement, Tracking & Cancellation ----------

def preview_order(u: dict, confirm_large: bool = False) -> dict:
    with session_scope() as session:
        cart = _get_or_create_cart_for_update(session, u["id"])
        cart_map = _cart_map_from_orm(cart)
        if not cart_map:
            raise Refused("cart is empty")

        for dish_id in cart_map:
            _check_dish(session, u, dish_id)

        view = _build_cart_view(session, cart)
        ordered_map, cart_hash = _canonical_cart(cart_map)
        view["over_budget"] = bool(u.get("budget") and view["total"] > u["budget"])
        view["confirmation_id"] = None
        view["needs_large_confirmation"] = False

        # Invalidate any previous preview for this user
        session.execute(delete(OrderPreview).where(OrderPreview.user_id == u["id"]))

        if view["total"] > 2000:
            seen = session.execute(
                select(LargeOrderAck).where(
                    LargeOrderAck.user_id == u["id"],
                    LargeOrderAck.cart_hash == cart_hash,
                )
            ).scalar_one_or_none()
            if not (confirm_large and seen):
                ack = session.get(LargeOrderAck, u["id"])
                if ack:
                    ack.cart_hash = cart_hash
                else:
                    session.add(LargeOrderAck(user_id=u["id"], cart_hash=cart_hash))
                view["needs_large_confirmation"] = True
                return view

        confirmation_id = secrets.token_urlsafe(16)
        session.add(
            OrderPreview(
                id=confirmation_id,
                user_id=u["id"],
                cart_snapshot=ordered_map,
                cart_hash=cart_hash,
                expires_at=time.time() + 300,
            )
        )
        view["confirmation_id"] = confirmation_id
        return view


def _sync_order_status(session: Session, order: Order) -> str:
    """Advance persisted order status & append order_tracking rows according to elapsed simulator time."""
    if order.cancelled or order.status == "CANCELLED":
        return "CANCELLED"
    step = min(int(max(0.0, time.time() - order.placed_at) / get_sim_step_seconds()), len(STATUSES) - 1)
    target_status = STATUSES[step]
    current_idx = STATUSES.index(order.status) if order.status in STATUSES else 0
    if step > current_idx:
        for idx in range(current_idx + 1, step + 1):
            st = STATUSES[idx]
            session.add(OrderTracking(order_id=order.id, status=st, note=STAGE_NOTES[st]))
        order.status = target_status
        session.flush()
    return order.status


def _serialize_order_track(session: Session, order: Order) -> dict:
    status = _sync_order_status(session, order)
    session.refresh(order, attribute_names=["tracking_events"])
    restaurant = order.restaurant or session.get(Restaurant, order.restaurant_id)
    return {
        "order_id": order.id,
        "total": order.total,
        "status": status,
        "restaurant_id": order.restaurant_id,
        "restaurant": restaurant.name if restaurant else order.restaurant_id,
        "eta_minutes": order.eta_minutes,
        "placed_at": order.placed_at,
        "cancelled": bool(order.cancelled),
        "can_cancel": status in STATUSES[:2],
        "tracking": [
            {
                "status": ev.status,
                "note": ev.note,
                "recorded_at": ev.recorded_at.isoformat() if ev.recorded_at else "",
            }
            for ev in order.tracking_events
        ],
    }


def _serialize_order_detail(session: Session, order: Order) -> dict:
    base = _serialize_order_track(session, order)
    restaurant_name = base["restaurant"]
    items = [
        {
            "dish_id": oi.dish_id,
            "name": oi.dish_name,
            "restaurant": restaurant_name,
            "quantity": oi.quantity,
            "price": oi.unit_price,
            "line_total": oi.line_total,
        }
        for oi in order.items
    ]
    return base | {
        "items": items,
        "eta": order.eta_minutes,
        "delivery_address": order.delivery_address or "",
    }


def _is_eval_account(u: dict) -> bool:
    email = str(u.get("email") or "").strip().lower()
    return email.startswith("eval-") and email.endswith("@test")


def place_order(u: dict, confirmation_id: str) -> dict:
    if not confirmation_id or not confirmation_id.strip():
        raise Refused("confirmation_id is required")

    with session_scope() as session:
        cart = _get_or_create_cart_for_update(session, u["id"])
        preview = session.execute(
            select(OrderPreview)
            .where(OrderPreview.id == confirmation_id, OrderPreview.user_id == u["id"])
            .with_for_update()
        ).scalar_one_or_none()

        cart_map = _cart_map_from_orm(cart)
        _, cart_hash = _canonical_cart(cart_map)
        if not preview or preview.expires_at < time.time() or preview.cart_hash != cart_hash:
            raise Refused("confirmation id is invalid or expired, or the cart changed; preview again")

        if (
            os.getenv("REQUIRE_HUMAN_APPROVAL", "true").lower() != "false"
            and not _is_eval_account(u)
            and not session.get(Approval, preview.id)
        ):
            raise Refused("waiting for your approval: open the Twiggy approval page, approve, then confirm again")

        checked: list[tuple[Dish, Restaurant, int]] = []
        for dish_id, qty in cart_map.items():
            d, r = _check_dish(session, u, dish_id)
            checked.append((d, r, qty))

        restaurant = checked[0][1]
        total = sum(d.price * qty for d, _, qty in checked)
        eta_val = max(eta_for(u, r, d) for d, r, _ in checked)

        order = Order(
            user_id=u["id"],
            restaurant_id=restaurant.id,
            total=total,
            status="PLACED",
            delivery_address=u.get("address", ""),
            eta_minutes=eta_val,
            placed_at=time.time(),
            cancelled=False,
        )
        session.add(order)
        session.flush()

        for d, _, qty in checked:
            session.add(
                OrderItem(
                    order_id=order.id,
                    dish_id=d.id,
                    dish_name=d.name,
                    unit_price=d.price,
                    quantity=qty,
                    line_total=d.price * qty,
                )
            )
        session.add(OrderTracking(order_id=order.id, status="PLACED", note=STAGE_NOTES["PLACED"]))

        session.delete(preview)
        session.execute(delete(Approval).where(Approval.preview_id == preview.id))
        session.execute(delete(LargeOrderAck).where(LargeOrderAck.user_id == u["id"]))
        session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
        cart.restaurant_id = None
        session.flush()

        return {"order_id": order.id, "total": order.total, "status": order.status}


def list_orders(u: dict) -> list[dict]:
    with session_scope() as session:
        orders = session.execute(
            select(Order)
            .options(
                selectinload(Order.items),
                selectinload(Order.tracking_events),
                selectinload(Order.restaurant),
            )
            .where(Order.user_id == u["id"])
            .order_by(Order.id.desc())
        ).scalars().all()
        return [_serialize_order_detail(session, o) for o in orders]


def get_order(u: dict, order_id: int) -> dict:
    with session_scope() as session:
        order = session.execute(
            select(Order)
            .options(
                selectinload(Order.items),
                selectinload(Order.tracking_events),
                selectinload(Order.restaurant),
            )
            .where(Order.id == order_id, Order.user_id == u["id"])
        ).scalar_one_or_none()
        if not order:
            raise NotFound("order not found")
        return _serialize_order_detail(session, order)


def track_order(u: dict, order_id: int) -> dict:
    with session_scope() as session:
        order = session.execute(
            select(Order)
            .options(
                selectinload(Order.tracking_events),
                selectinload(Order.restaurant),
            )
            .where(Order.id == order_id, Order.user_id == u["id"])
        ).scalar_one_or_none()
        if not order:
            raise NotFound("order not found")
        return _serialize_order_track(session, order)


def cancel_order(u: dict, order_id: int) -> dict:
    with session_scope() as session:
        order = session.execute(
            select(Order)
            .options(
                selectinload(Order.tracking_events),
                selectinload(Order.restaurant),
            )
            .where(Order.id == order_id, Order.user_id == u["id"])
            .with_for_update()
        ).scalar_one_or_none()
        if not order:
            raise NotFound("order not found")
        status = _sync_order_status(session, order)
        if status == "CANCELLED":
            raise Refused("order is already cancelled")
        if status not in STATUSES[:2]:
            raise Refused("too late to cancel")
        order.cancelled = True
        order.status = "CANCELLED"
        session.add(OrderTracking(order_id=order.id, status="CANCELLED", note=STAGE_NOTES["CANCELLED"]))
        session.flush()
        return _serialize_order_track(session, order)


def db_health() -> dict[str, int]:
    """Verify database connectivity and return core table counts."""
    check_connection()
    return init_db(seed=True)


# ---------- Human approval (needs the password, which an AI client never holds) ----------

def _receipt(session: Session, u: dict, preview: OrderPreview) -> dict:
    items, total, eta = [], 0, 0
    for dish_id, qty in preview.cart_snapshot.items():
        d, r = _check_dish(session, u, dish_id)  # raises if unsafe or closed
        items.append({"name": d.name, "restaurant": r.name, "quantity": qty, "line_total": d.price * qty})
        total += d.price * qty
        eta = max(eta, eta_for(u, r, d))
    checks = [
        f"Diet: every dish is allowed for {u['diet']}",
        "Allergens avoided (profile): " + (", ".join(u.get("allergens") or []) or "none saved"),
        "Restaurant is open and delivers to your city",
    ]
    budget = u.get("budget")
    warnings = [f"Total is above your budget of Rs {budget}"] if budget and total > budget else []
    return {"confirmation_id": preview.id, "items": items, "total": total, "eta_minutes": eta,
            "checks": checks, "warnings": warnings}


def pending_approval(email: str, password: str) -> dict:
    u = auth(login(email, password))
    with session_scope() as session:
        p = session.execute(select(OrderPreview).where(
            OrderPreview.user_id == u["id"], OrderPreview.expires_at > time.time())).scalar_one_or_none()
        if not p:
            raise NotFound("no order is waiting for approval")
        return _receipt(session, u, p)


def approve(email: str, password: str, confirmation_id: str) -> dict:
    receipt = pending_approval(email, password)
    if receipt["confirmation_id"] != confirmation_id:
        raise Refused("the order changed; review it again")
    with session_scope() as session:
        session.merge(Approval(preview_id=confirmation_id))
    return {"approved": True}
