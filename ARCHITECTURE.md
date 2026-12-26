# Architecture

Twiggy Genie runs a single backend process serving both the FastAPI REST API and a Streamable HTTP MCP server at `/mcp`. Both layers delegate business logic and safety guardrails to `backend/twiggy/core.py`, backed by PostgreSQL (SQLAlchemy 2.0 + `psycopg3`).

## System Diagram

```mermaid
flowchart LR
    UI["React SPA (frontend/index.html)"] -->|"REST + SSE (/api/*, /restaurants, /orders/*)"| WEB["FastAPI Web App (twiggy.web)"]
    APPROVE["Approval Page (frontend/approve.html)"] -->|"POST /api/approval/*"| WEB
    EXT["External MCP Clients (Inspector / Claude / Cursor)"] -->|"Streamable HTTP + Bearer token (/mcp)"| MCP["FastMCP Server (twiggy.server)"]
    REST["REST Clients / eval.py"] -->|"HTTP + Bearer token"| WEB

    WEB --> AGENT["Genie Agent (twiggy.agent)"]
    AGENT -->|"Internal loopback /mcp"| MCP
    AGENT -.->|"Optional OpenAI-compatible API (Groq)"| LLM["LLM Provider"]
    AGENT -->|"Fallback when no LLM key"| RULES["Offline Rule-Based Planner"]

    WEB --> CORE["Business Logic & Guardrails (twiggy.core)"]
    MCP --> CORE
    CORE --> DB[("PostgreSQL / Neon (SQLAlchemy + psycopg3)")]
    SEED["JSON Catalog (restaurants.json, dishes.json)"] -->|"Idempotent seed on init"| DB
```

- **Frontend:** single-page React HTML app (`frontend/index.html`) + standalone approval page (`frontend/approve.html`), served either by `frontend/serve.py` (which injects `API_BASE_URL` at `/config.js`) or as a static site generating `config.js` at build time.
- **Backend entrypoints:**
  - `backend/twiggy/server.py`: defines the 8 MCP tools (`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) and core REST routes, mounting FastMCP at `/` (exposing `/mcp`).
  - `backend/twiggy/web.py`: adds CORS, Genie chat (`/api/chat`, `/api/chat/stream`), live order tracking SSE (`/orders/{order_id}/events`), approval endpoints (`/api/approval/pending`, `/api/approval/approve`), and keeps the `/mcp` mount last.
  - When `PORT` is set (Docker / Render), `_mcp_url()` routes internal Genie→MCP calls to `http://127.0.0.1:<PORT>/mcp` to avoid public proxy hairpins; `MCP_URL` can override it explicitly.

## Data Model

Defined in `backend/twiggy/models.py` (12 PostgreSQL tables via SQLAlchemy 2.0 ORM). Schema initialization uses `pg_advisory_xact_lock(727001)` + `Base.metadata.create_all`, then idempotently seeds 120 restaurants and 3,000 dishes from `backend/data/`.

```mermaid
erDiagram
    users ||--o{ tokens : "has"
    users ||--o| carts : "owns"
    users ||--o{ previews : "creates"
    users ||--o| large_ack : "acknowledges"
    users ||--o{ orders : "places"
    restaurants ||--o{ dishes : "serves"
    restaurants ||--o{ carts : "selected in"
    restaurants ||--o{ orders : "fulfills"
    carts ||--o{ cart_items : "contains"
    dishes ||--o{ cart_items : "referenced by"
    orders ||--o{ order_items : "contains"
    dishes ||--o{ order_items : "snapshot of"
    orders ||--o{ order_tracking : "tracks"
```

| Table | Primary Key | Key Columns & Constraints |
|---|---|---|
| `users` | `id` (int) | `email` (unique), `password_hash` (PBKDF2-SHA256), `diet` (`veg`/`jain`/`eggetarian`/`nonveg`), `city`, `allergens` (`JSONB`), `budget` (≥0), `address`, `lat`, `lng`, `created_at` |
| `tokens` | `hash` (SHA-256 hex) | `user_id` (FK → `users.id`, cascade), `created_at` |
| `restaurants` | `id` (str) | `name`, `city`, `cuisine`, `description` (never returned to API/MCP), `lat`, `lng`, `rating` (0–5), `open_hours`, `is_open`, `price_band` (1–4) |
| `dishes` | `id` (str) | `restaurant_id` (FK → `restaurants.id`, cascade), `name`, `veg_type` (`veg`/`egg`/`nonveg`), `jain_friendly`, `spice_level` (0–5), `allergens` (`JSONB`), `price` (≥0), `prep_minutes` (≥0), `rating` (0–5) |
| `carts` | `id` (int) | `user_id` (unique FK → `users.id`, cascade), `restaurant_id` (nullable FK → `restaurants.id`, set null), `updated_at` |
| `cart_items` | `id` (int) | `cart_id` (FK → `carts.id`), `dish_id` (FK → `dishes.id`), `quantity` (1–50); unique `(cart_id, dish_id)` |
| `previews` | `id` (confirmation ID) | `user_id` (FK → `users.id`, cascade), `cart_snapshot` (`JSONB`), `cart_hash`, `expires_at` (+300s), `created_at` |
| `large_ack` | `user_id` (FK → `users.id`) | `cart_hash`, `created_at` (tracks first preview acknowledgment when `total > 2000`) |
| `orders` | `id` (int) | `user_id` (FK → `users.id`), `restaurant_id` (FK → `restaurants.id`), `total` (≥0), `status` (`PLACED`/`ACCEPTED`/`PREPARING`/`OUT_FOR_DELIVERY`/`DELIVERED`/`CANCELLED`), `delivery_address`, `eta_minutes`, `placed_at`, `cancelled`, `created_at` |
| `order_items` | `id` (int) | `order_id` (FK → `orders.id`, cascade), `dish_id` (FK → `dishes.id`), `dish_name`, `unit_price`, `quantity` (≥1), `line_total` |
| `order_tracking` | `id` (int) | `order_id` (FK → `orders.id`, cascade), `status`, `note`, `recorded_at` |
| `approvals` | `preview_id` (str) | Stores password-verified human approval for a pending order preview |

## Guardrails in `core.py`

- **Diet & allergens:** checked at search, add to cart, preview, and place order.
- **Confirmation ID:** random (`secrets.token_urlsafe(16)`), 5-minute expiry, single-use (consumed on order placement and invalidated on new preview), tied to `user_id` and exact `cart_hash`. A model cannot invent one.
- **Large orders:** when `total > 2000`, the first `preview_order` records `large_ack` for that `cart_hash` and returns `confirmation_id: null` with `needs_large_confirmation: true`. A second preview with `confirm_large=true` is required to get a confirmation ID.
- **Prompt-injection isolation:** `restaurants.description` is stored in PostgreSQL but never serialized into REST responses or MCP tool outputs, so untrusted text has no path to the model.
- **Cart & restaurant rules:** one restaurant per cart; closed restaurants (`is_open=false`) are refused; cancellation is allowed only while `status` is `PLACED` or `ACCEPTED`.
- **Auth storage:** passwords use salted PBKDF2-HMAC-SHA256 (200,000 iterations); Bearer tokens are stored only as SHA-256 hashes.
- **Human approval:** when `REQUIRE_HUMAN_APPROVAL=true`, `place_order` requires an entry in `approvals` written via password-verified `/api/approval/approve` (used by `frontend/approve.html`). `eval-*@test` accounts bypass this step for automated evals. Consumed approval rows are deleted on order placement.

## Ask vs. Act in Genie

- In LLM mode (`backend/twiggy/agent.py`), `preview_order` and `place_order` are **filtered out** of the tool list exposed to the model and blocked in tool dispatch.
- Application code calls `preview_order` after cart updates and calls `place_order` only after an explicit `"yes"` reply to that preview.
- Vague requests are instructed to ask a single clarifying question.
- When a requested dish is unavailable, the offline planner preserves natural dish word order, stores numbered safe alternatives in `state["last_dishes"]`, and hints that quantities pushing totals above `₹2,000` still require the two-step large-order confirmation.

## Key Trade-offs

| Decision | Benefit | Trade-off |
|---|---|---|
| Single backend process (FastAPI + FastMCP) | Simple deployment on one free Render Web Service; shared `twiggy.core` logic | Couples web and MCP scaling/restarts |
| Internal `127.0.0.1:<PORT>/mcp` when `PORT` is set | Avoids HTTPS proxy redirects and public edge hairpins on Render | Assumes MCP and web run in the same container (override with `MCP_URL` if split) |
| In-memory `sessions` dict for chat history | Zero extra schema/latency for demo chats | History resets on restart or Render free-tier sleep; single-worker only |
| `Base.metadata.create_all` + advisory lock | Zero-step startup and idempotent seeding on Neon/Docker | No versioned schema migrations (e.g., Alembic) for evolving tables |
| Offline rule-based planner fallback | Works with no API key and avoids Groq daily rate-limit outages | Less flexible phrasing than an LLM |
| Password-verified `/approve.html` gate | Out-of-band human approval that an AI model cannot forge (never holds password) | Extra step per order when `REQUIRE_HUMAN_APPROVAL=true`; external MCP clients still bypass it if disabled |
| `is_open` flag only (`open_hours` not parsed) | Simple, deterministic restaurant availability | Displayed `open_hours` string does not affect ordering eligibility |
| Simulated ETA & elapsed-time status progression | Reproducible demo/testing without external maps or couriers | Straight-line distance (~20 km/h) and timer stages are not real delivery telemetry |
| Render + Neon free tiers | Zero hosting cost | Spin-down sleep on Render (~30–60s wake) and compute suspend on Neon (mitigated with `connect_timeout=15`) |
