"""Pydantic v2 request and response schemas shared by REST APIs and MCP tools."""
from pydantic import BaseModel, Field


# ---------- Auth / Profile ----------

class Profile(BaseModel):
    diet: str
    city: str
    allergens: list[str] = Field(default_factory=list)
    budget: int = Field(default=500, ge=0)
    address: str = ""
    lat: float | None = None
    lng: float | None = None


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=255)


class SignupRequest(LoginRequest):
    profile: Profile


class TokenResponse(BaseModel):
    token: str


class UserProfileResponse(Profile):
    id: int
    email: str | None = None


# ---------- Catalog ----------

class Dish(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: str
    spice_level: int
    allergens: list[str]
    price: int
    rating: float
    eta_minutes: int
    jain_friendly: bool = False
    restaurant_name: str | None = None
    cuisine: str | None = None
    city: str | None = None


class Restaurant(BaseModel):
    id: str
    name: str
    cuisine: str
    rating: float
    dishes: list[Dish]


class RestaurantSummary(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    rating: float
    open_hours: str
    is_open: bool
    open: bool
    price_band: int
    eta: int
    for_two: int
    pure_veg: bool
    dish_count: int
    dishes: list[str]


class RestaurantDetail(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    rating: float
    open_hours: str
    is_open: bool
    price_band: int
    lat: float
    lng: float
    eta: int | None = None
    for_two: int | None = None
    pure_veg: bool = False
    dish_count: int = 0


class BrowseResponse(BaseModel):
    city: str
    restaurants: list[RestaurantSummary]


class Menu(BaseModel):
    restaurant_id: str
    name: str
    is_open: bool
    city: str | None = None
    cuisine: str | None = None
    rating: float | None = None
    open_hours: str | None = None
    dishes: list[Dish]


# ---------- Cart ----------

class CartAddRequest(BaseModel):
    dish_id: str = Field(min_length=1, max_length=32)
    quantity: int = Field(default=1, ge=0, le=50)
    set_quantity: bool = False


class Item(BaseModel):
    dish_id: str
    name: str
    restaurant: str
    quantity: int
    price: int
    line_total: int
    allergens: list[str] = []
    veg_type: str = ""
    jain_friendly: bool = False


class Cart(BaseModel):
    items: list[Item]
    total: int


# ---------- Orders ----------

class PreviewRequest(BaseModel):
    confirm_large: bool = False


class Preview(Cart):
    over_budget: bool
    needs_large_confirmation: bool
    confirmation_id: str | None


class ConfirmOrderRequest(BaseModel):
    confirmation_id: str = Field(min_length=1, max_length=128)


class TrackingEvent(BaseModel):
    status: str
    note: str
    recorded_at: str


class Order(BaseModel):
    order_id: int
    total: int
    status: str


class OrderTrack(Order):
    restaurant_id: str | None = None
    restaurant: str | None = None
    eta_minutes: int | None = None
    placed_at: float | None = None
    cancelled: bool = False
    can_cancel: bool = False
    tracking: list[TrackingEvent] = Field(default_factory=list)


class OrderDetail(OrderTrack):
    items: list[Item] = Field(default_factory=list)
    eta: int | None = None
    delivery_address: str = ""


# ---------- Chat / Health ----------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ToolTrace(BaseModel):
    tool: str
    args: dict
    ok: bool


class ChatResponse(BaseModel):
    reply: str
    tools: list[ToolTrace]
    mode: str


class HealthResponse(BaseModel):
    status: str
    database: str
    driver: str
    counts: dict[str, int]
    llm_mode: str
