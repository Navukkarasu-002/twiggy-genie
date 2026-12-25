"""One process serves the FastAPI REST API and the remote MCP endpoint at /mcp.

Both REST routes and MCP tools call twiggy.core (PostgreSQL + SQLAlchemy ORM)
so business logic and safety guardrails live in one place.
"""
import secrets
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy.exc import SQLAlchemyError

from . import core, schemas as S
from .config import llm_configured

mcp = FastMCP(
    "twiggy",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def me(ctx: Context) -> dict:
    header = ctx.request_context.request.headers.get("authorization", "")
    return core.auth(header.removeprefix("Bearer ").strip())


# ---------- 8 MCP Tools (all backed by PostgreSQL via twiggy.core) ----------

@mcp.tool()
def search_restaurants(
    ctx: Context,
    name: str | None = None,
    dish: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
) -> list[S.Restaurant]:
    """Search open restaurants in your city. Only dishes safe for your diet and allergens are returned."""
    return core.search_restaurants(
        me(ctx), name, dish, cuisine, veg_only, max_price, min_rating, max_eta, min_spice, max_spice
    )


@mcp.tool()
def get_menu(ctx: Context, restaurant_id: str) -> S.Menu:
    """Menu of a restaurant, filtered to dishes safe for you."""
    return core.get_menu(me(ctx), restaurant_id)


@mcp.tool()
def add_to_cart(ctx: Context, dish_id: str, quantity: int = 1, set_quantity: bool = False) -> S.Cart:
    """Add a dish. set_quantity=true replaces the quantity (0 removes)."""
    return core.add_to_cart(me(ctx), dish_id, quantity, set_quantity)


@mcp.tool()
def view_cart(ctx: Context) -> S.Cart:
    """Show the cart."""
    return core.view_cart(me(ctx))


@mcp.tool()
def preview_order(ctx: Context, confirm_large: bool = False) -> S.Preview:
    """Preview and get a confirmation id; show it and wait for the user's yes. Set confirm_large only after the user agrees to a total above Rs 2000."""
    return core.preview_order(me(ctx), confirm_large)


@mcp.tool()
def place_order(ctx: Context, confirmation_id: str) -> S.Order:
    """Place the previewed order, only after the user said yes."""
    return core.place_order(me(ctx), confirmation_id)


@mcp.tool()
def track_order(ctx: Context, order_id: int) -> S.Order:
    """Order status."""
    data = core.track_order(me(ctx), order_id)
    return {"order_id": data["order_id"], "total": data["total"], "status": data["status"]}


@mcp.tool()
def cancel_order(ctx: Context, order_id: int) -> S.Order:
    """Cancel an order that is not yet being prepared."""
    data = core.cancel_order(me(ctx), order_id)
    return {"order_id": data["order_id"], "total": data["total"], "status": data["status"]}


mcp_app = mcp.streamable_http_app()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Twiggy Genie Commerce API",
    description="REST API and MCP server backed by PostgreSQL + SQLAlchemy ORM (psycopg3).",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_error_handler(_request: Request, _exc: SQLAlchemyError):
    return JSONResponse(
        status_code=503,
        content={"detail": "Database temporarily unavailable. Please verify PostgreSQL is running and configured."},
    )


def run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except core.Unauthorized as e:
        raise HTTPException(status_code=401, detail=str(e))
    except core.NotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except core.Refused as e:
        raise HTTPException(status_code=400, detail=str(e))


def user(authorization: str) -> dict:
    return run(core.auth, authorization.removeprefix("Bearer ").strip())


def optional_user(authorization: str) -> dict | None:
    if authorization and authorization.strip():
        return user(authorization)
    return None


# ---------- Health & Auth ----------

@app.get("/health", response_model=S.HealthResponse, tags=["System"])
def health():
    try:
        counts = core.db_health()
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="PostgreSQL connection failed. Check DATABASE_URL and ensure PostgreSQL is running.",
        )
    return {
        "status": "ok",
        "database": "postgresql",
        "driver": "psycopg3",
        "counts": counts,
        "llm_mode": "llm" if llm_configured() else "offline_rules",
    }


@app.post("/auth/signup", response_model=S.TokenResponse, status_code=201, tags=["Auth"])
@app.post("/api/signup", response_model=S.TokenResponse, status_code=201, tags=["Auth"])
def signup(b: S.SignupRequest):
    return {"token": run(core.signup, b.email, b.password, b.profile.model_dump())}


@app.post("/auth/login", response_model=S.TokenResponse, tags=["Auth"])
@app.post("/api/login", response_model=S.TokenResponse, tags=["Auth"])
def login(b: S.LoginRequest):
    return {"token": run(core.login, b.email, b.password)}


@app.post("/api/eval/token", response_model=S.TokenResponse, status_code=201, tags=["Auth"])
def eval_token(p: S.Profile):
    return {"token": run(core.signup, f"eval-{secrets.token_hex(8)}@test", secrets.token_hex(16), p.model_dump())}


# ---------- Primary REST API Endpoints ----------

@app.get("/restaurants", response_model=list[S.RestaurantSummary], tags=["Restaurants"])
def get_all_restaurants(
    city: str | None = Query(default=None, description="Filter by city (ignored when authenticated)"),
    name: str | None = Query(default=None, description="Case-insensitive restaurant name search"),
    cuisine: str | None = Query(default=None, description="Filter by cuisine"),
    open_only: bool = Query(default=False, description="Only return open restaurants"),
    pure_veg: bool = Query(default=False, description="Only return pure-veg restaurants"),
    min_rating: float | None = Query(default=None, ge=0, le=5),
    max_price_for_two: int | None = Query(default=None, ge=0),
    max_eta: int | None = Query(default=None, ge=0),
    authorization: str = Header(""),
):
    u = optional_user(authorization)
    data = run(
        core.list_restaurants,
        u=u,
        city=city,
        name=name,
        cuisine=cuisine,
        open_only=open_only,
        pure_veg=pure_veg,
        min_rating=min_rating,
        max_price_for_two=max_price_for_two,
        max_eta=max_eta,
    )
    return data["restaurants"]


@app.get("/restaurants/{restaurant_id}", response_model=S.RestaurantDetail, tags=["Restaurants"])
def get_restaurant_detail(
    restaurant_id: str,
    city: str | None = Query(default=None),
    authorization: str = Header(""),
):
    u = optional_user(authorization)
    return run(core.get_restaurant, restaurant_id, u=u, city=city)


@app.get("/restaurants/{restaurant_id}/menu", response_model=S.Menu, tags=["Restaurants"])
def get_restaurant_menu(
    restaurant_id: str,
    city: str | None = Query(default=None),
    authorization: str = Header(""),
):
    u = optional_user(authorization)
    return run(core.get_menu, u, restaurant_id)


@app.get("/dishes", response_model=list[S.Dish], tags=["Dishes"])
def get_dishes(
    q: str | None = Query(default=None, description="Search by dish name, restaurant name, or cuisine"),
    city: str | None = Query(default=None),
    restaurant_id: str | None = Query(default=None),
    cuisine: str | None = Query(default=None),
    veg_only: bool = Query(default=False),
    min_price: int | None = Query(default=None, ge=0),
    max_price: int | None = Query(default=None, ge=0),
    min_rating: float | None = Query(default=None, ge=0, le=5),
    max_eta: int | None = Query(default=None, ge=0),
    min_spice: int | None = Query(default=None, ge=0, le=5),
    max_spice: int | None = Query(default=None, ge=0, le=5),
    open_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    authorization: str = Header(""),
):
    u = optional_user(authorization)
    return run(
        core.search_dishes,
        u=u,
        city=city,
        q=q,
        restaurant_id=restaurant_id,
        cuisine=cuisine,
        veg_only=veg_only,
        min_price=min_price,
        max_price=max_price,
        min_rating=min_rating,
        max_eta=max_eta,
        min_spice=min_spice,
        max_spice=max_spice,
        open_only=open_only,
        limit=limit,
    )


@app.post("/cart/add", response_model=S.Cart, tags=["Cart"])
@app.post("/api/cart", response_model=S.Cart, tags=["Cart"])
def add_cart_item(b: S.CartAddRequest, authorization: str = Header("")):
    return run(core.add_to_cart, user(authorization), b.dish_id, b.quantity, b.set_quantity)


@app.get("/cart", response_model=S.Cart, tags=["Cart"])
@app.get("/api/cart", response_model=S.Cart, tags=["Cart"])
def get_cart(authorization: str = Header("")):
    return run(core.view_cart, user(authorization))


@app.post("/orders/preview", response_model=S.Preview, tags=["Orders"])
@app.post("/api/orders/preview", response_model=S.Preview, tags=["Orders"])
def create_order_preview(
    confirm_large: bool = Query(default=False),
    body: S.PreviewRequest | None = Body(default=None),
    authorization: str = Header(""),
):
    flag = bool(confirm_large or (body.confirm_large if body else False))
    return run(core.preview_order, user(authorization), flag)


@app.post("/orders/confirm", response_model=S.Order, status_code=201, tags=["Orders"])
def confirm_order(
    body: S.ConfirmOrderRequest | None = Body(default=None),
    confirmation_id: str | None = Query(default=None),
    authorization: str = Header(""),
):
    cid = (body.confirmation_id if body else None) or confirmation_id or ""
    return run(core.place_order, user(authorization), cid)


@app.get("/orders", response_model=list[S.OrderDetail], tags=["Orders"])
@app.get("/api/orders", response_model=list[S.OrderDetail], tags=["Orders"])
def get_all_orders(authorization: str = Header("")):
    return run(core.list_orders, user(authorization))


@app.get("/orders/{order_id}", response_model=S.OrderDetail, tags=["Orders"])
def get_order_detail(order_id: int, authorization: str = Header("")):
    return run(core.get_order, user(authorization), order_id)


@app.get("/orders/{order_id}/track", response_model=S.OrderTrack, tags=["Orders"])
def get_order_tracking(order_id: int, authorization: str = Header("")):
    return run(core.track_order, user(authorization), order_id)


@app.post("/orders/{order_id}/cancel", response_model=S.OrderTrack, tags=["Orders"])
@app.post("/api/orders/{order_id}/cancel", response_model=S.OrderTrack, tags=["Orders"])
def cancel_user_order(order_id: int, authorization: str = Header("")):
    return run(core.cancel_order, user(authorization), order_id)


# ---------- Backwards-Compatible /api Routes ----------

@app.get("/api/restaurants", response_model=list[S.Restaurant], tags=["Legacy API"])
def api_restaurants(
    authorization: str = Header(""),
    name: str | None = None,
    dish: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
):
    return run(core.search_restaurants, user(authorization), name, dish, cuisine, veg_only, max_price, min_rating, max_eta)


@app.get("/api/restaurants/{rid}/menu", response_model=S.Menu, tags=["Legacy API"])
def api_menu(rid: str, authorization: str = Header("")):
    return run(core.get_menu, user(authorization), rid)


@app.post("/api/orders", response_model=S.Order, status_code=201, tags=["Legacy API"])
def api_place_order(confirmation_id: str, authorization: str = Header("")):
    return run(core.place_order, user(authorization), confirmation_id)


@app.get("/api/orders/{oid}", response_model=S.OrderTrack, tags=["Legacy API"])
def api_track_order(oid: int, authorization: str = Header("")):
    return run(core.track_order, user(authorization), oid)


app.mount("/", mcp_app)  # exposes /mcp (kept last)
