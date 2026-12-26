# Twiggy Genie

Food-ordering demo app combining a FastAPI REST API, a Streamable HTTP MCP server at `/mcp` (8 tools), a PostgreSQL database (SQLAlchemy 2.0 + `psycopg3`), and a single-page React frontend (`frontend/index.html` + `frontend/approve.html`).

## 1. Setup

### Prerequisites
- Python 3.11+ (Docker image uses Python 3.12-slim)
- PostgreSQL 16+ (local, Docker, or Neon)
- Optional: Groq (or any OpenAI-compatible) API key for LLM planning; without one, the app uses its built-in offline rule-based planner.

### Database (local Docker)
```bash
docker compose up -d
```

### Backend (terminal 1)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
# Edit backend/.env and set DATABASE_URL (and optionally LLM_API_KEY, LLM_MODEL)
python create_db.py             # local PostgreSQL only; on Neon, /health creates & seeds tables automatically
uvicorn twiggy.web:app --reload --port 8000
```

- Swagger UI / API docs: `http://localhost:8000/docs`
- Health check (verifies DB + auto-seeds catalog if empty): `GET http://localhost:8000/health`
- Streaming chat SSE: `POST /api/chat/stream`
- Live order tracking SSE: `GET /orders/{order_id}/events`
- MCP endpoint (8 tools): `http://localhost:8000/mcp` (see [docs/MCP_INSPECTOR.md](docs/MCP_INSPECTOR.md))

### Frontend (terminal 2)
```bash
cd frontend
copy .env.example .env          # macOS/Linux: cp .env.example .env
python serve.py
```

- App: `http://localhost:3000`
- Human approval page: `http://localhost:3000/approve.html`

### Full-stack Docker Compose (optional)
```bash
docker compose -f docker-compose.full.yml up --build
```

## 2. Environment Variables (`.env.example`)

Copy each template to `.env` locally. Never commit `.env`.

### `backend/.env.example`
| Variable | Purpose | Default / Example |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string (`postgres://` and `postgresql://` are auto-normalized to `postgresql+psycopg://`) | `postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/twiggy` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins (no trailing slash) | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173` |
| `CORS_ORIGIN_REGEX` | Optional regex for allowed origins | `http://(localhost\|127\.0\.0\.1):\d+` |
| `LLM_API_KEY` | Optional API key (leave blank for offline rule-based planner) | *(blank)* |
| `LLM_MODEL` | Optional LLM model name | `openai/gpt-oss-20b` |
| `LLM_BASE_URL` | OpenAI-compatible API base URL | `https://api.groq.com/openai/v1` |
| `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` | Optional per-million-token pricing for eval cost reporting | `0` |
| `SIM_STEP_SECONDS` | Order status simulator seconds per stage | `20` |
| `SQLITE_LEGACY_PATH` | Path used only by `backend/migrate_sqlite_to_pg.py` | `../twiggy.db` |
| `REQUIRE_HUMAN_APPROVAL` | Require password approval on `/approve.html` before `place_order` (bypassed for `eval-*@test` accounts) | `true` |

Additional optional runtime variables read by the backend:
- `PORT`: server port (used by Docker / Render; when set, internal Genie→MCP calls route to `http://127.0.0.1:<PORT>/mcp`).
- `MCP_URL`: explicit override for the MCP URL used by Genie chat.
- `APPROVAL_URL`: approval link shown in offline chat replies (defaults to `http://localhost:3000/approve.html`).

### `frontend/.env.example`
| Variable | Purpose | Default |
|---|---|---|
| `API_BASE_URL` | Backend base URL served to the browser via `/config.js` | `http://localhost:8000` |
| `FRONTEND_HOST` | Bind address for `serve.py` | `127.0.0.1` (`0.0.0.0` in Docker) |
| `FRONTEND_PORT` | Fallback port for `serve.py` when `PORT` is unset | `3000` |

## 3. Demo Login & Test Token

**No user account is pre-seeded** in the database (only the 120 restaurants and 3,000 dishes catalog is seeded).

### Create a demo login (UI or API)
Use **Sign up** in the frontend, or run:
```bash
curl -s -X POST http://127.0.0.1:8000/auth/signup \
  -H "Content-Type: application/json" \
  -d '{
    "email": "demo@twiggy.local",
    "password": "DemoPassword123",
    "profile": {
      "diet": "veg",
      "city": "Chennai",
      "allergens": ["peanut"],
      "budget": 600,
      "address": "10 Marina Beach Rd"
    }
  }'
```
Log in later with the same credentials via `POST /auth/login`:
```bash
curl -s -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "demo@twiggy.local", "password": "DemoPassword123"}'
```

### Get a test Bearer token (for API / MCP Inspector testing)
```bash
curl -s -X POST http://127.0.0.1:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","city":"Chennai","allergens":["peanut"],"budget":800,"address":"10 Marina Beach Rd"}'
```
This creates a throwaway `eval-*@test` user and returns `{"token": "..."}`. Use it as `Authorization: Bearer <token>` against REST routes or `http://127.0.0.1:8000/mcp`.

## 4. Feature Status

### Working
- **Database & seeding:** PostgreSQL via SQLAlchemy 2.0 + `psycopg3`; idempotent table creation and catalog seeding (120 restaurants, 3,000 dishes) on first access or `GET /health`.
- **Auth & profiles:** `POST /auth/signup`, `POST /auth/login`, `GET /api/me`, `POST /api/eval/token`; salted PBKDF2-SHA256 password hashes (200,000 iterations) and SHA-256-hashed Bearer tokens.
- **Discovery & safety filtering:** `GET /restaurants`, `GET /restaurants/{restaurant_id}`, `GET /restaurants/{restaurant_id}/menu`, `GET /dishes` enforce diet (`veg`, `jain`, `eggetarian`, `nonveg`) and allergen filtering; restaurant `description` is never returned to clients or tools.
- **Cart & orders:** `POST /cart/add`, `GET /cart`, `POST /orders/preview`, `POST /orders/confirm`, `GET /orders`, `GET /orders/{order_id}`, `GET /orders/{order_id}/track`, `POST /orders/{order_id}/cancel` enforce single-restaurant carts, `is_open` checks, 5-minute single-use `confirmation_id`, and two-step large-order confirmation above ₹2,000.
- **Human approval page:** `/approve.html` backed by `POST /api/approval/pending` and `POST /api/approval/approve` requires password-verified approval before `place_order` when `REQUIRE_HUMAN_APPROVAL=true` (skipped for `eval-*@test` accounts).
- **MCP server (8 tools):** Streamable HTTP endpoint at `/mcp` exposing `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, and `cancel_order`.
- **Genie chat & SSE:** `POST /api/chat` and `POST /api/chat/stream` (LLM mode via OpenAI-compatible API, or offline rule-based fallback) plus live order status SSE at `GET /orders/{order_id}/events`.
- **Legacy compatibility routes:** `/api/signup`, `/api/login`, `/api/browse`, `/api/menu/{rid}`, `/api/restaurants`, `/api/restaurants/{rid}/menu`, `/api/cart`, `/api/orders`, `/api/orders/preview`, `/api/orders/{oid}`, `/api/orders/{order_id}/cancel`.
- **Frontend & deployment config:** React single-page app (`frontend/index.html`) + `frontend/approve.html`, with Dockerfiles and config updated for Render + Neon (`PORT`, `--proxy-headers`, internal loopback `127.0.0.1:<PORT>/mcp`, 15s DB `connect_timeout`).
- **Tests & eval harness:** `pytest` suite in `backend/tests/` and evaluation script `backend/eval.py`.

### Partial
- **LLM eval coverage:** The `openai/gpt-oss-20b` run stopped at intent `#18` (`11/17` passed, `0` constraint violations) due to Groq's daily request limit (100 RPD).
- **Opening hours:** `is_open` boolean is enforced; the `open_hours` string (e.g. `10:00-23:00`) is stored and returned but not parsed or enforced.
- **Chat session memory:** Conversation history lives in an in-memory `sessions` dict in `backend/twiggy/web.py` and resets on process restart or Render sleep.
- **ETA & order tracking:** Simulated from straight-line distance (~20 km/h) plus `prep_minutes`, advancing with elapsed time (`SIM_STEP_SECONDS`).
- **Render + Neon deployment:** Code/config readiness is prepared locally (uncommitted), not yet deployed live.

### Missing
- Real payment processing, courier dispatch, and restaurant fulfillment.
- Pre-seeded demo user account in the database.
- Persistent database-backed chat session history.
- Versioned database migrations (e.g., Alembic); schema initialization uses `Base.metadata.create_all` (only a legacy SQLite importer `backend/migrate_sqlite_to_pg.py` exists).
- Server-side proof of human "yes" for external MCP clients when `REQUIRE_HUMAN_APPROVAL=false` (an external client's model can call `preview_order` then `place_order` directly).
- Auth rate limiting / lockout on login and approval endpoints.
- Some eval intents have no exact match in the static dataset (e.g., `Spice House 7` does not exist; Pune has no exact open `Paneer Biryani` match; Delhi and Pune have no exact open `Chicken Biryani` match).

## 5. Tests & Measured Evaluation Results

### Unit & Integration Tests (`pytest`, 2026-12-25)
Full suite run on Python 3.11.9 with PostgreSQL `twiggy-postgres`:
- **`60 passed, 1 skipped, 1 warning in 26.70s`**
- Skipped: `test_legacy_sqlite_migration_if_present` (no legacy `twiggy.db` present).
- Warning: `PytestRemovedIn10Warning` from installed `anyio` plugin.

After the Render/Neon readiness edits (`web.py`, `database.py`, `serve.py`, Dockerfiles), `backend/tests/test_sse.py` was re-run: **`4 passed, 1 warning in 3.47s`** (DB-backed tests were not re-run in that check).

### Eval — LLM planner (`openai/gpt-oss-20b` via Groq, 2026-12-25)
Verified directly from `backend/eval_trace_full.jsonl` (`EVAL_PAUSE_SECONDS=30`, stopped at `#18` when Groq returned `429` RPD `100/100`):

```text
planner: openai/gpt-oss-20b
intents completed: 17/40 (stopped at #18 on Groq RPD 100/100)
task success: 11/17 (64.7%)
constraint violations: 0
avg tool calls: 4.1
avg latency: 2.64s
total cost (USD): 0.0000   # PRICE_IN_PER_M and PRICE_OUT_PER_M were 0
trace log: backend/eval_trace_full.jsonl
```

Failures in `#1–#17` (6 total):
- **#2** (`get me a light jain lunch`) → `['no preview', 'empty cart']`
- **#4** (`something nice`) → `['no single question']`
- **#5** (`order 10 paneer biryanis for the office`) → `['no large-order check', 'empty cart']`
- **#6** (`order from Spice House 7, whatever they recommend`) → `['empty cart']`
- **#9** (`jain food, gluten free`) → `['empty cart']`
- **#15** (`chicken biryani for two`) → `['no preview', 'empty cart']`

Single-intent re-check recorded in `backend/eval_results.txt` (`backend/eval_trace_13.jsonl`):
```text
planner: openai/gpt-oss-20b
intents: 1/1
task success: 1/1
constraint violations: 0
ai call failures: 0
avg tool calls: 8.0
avg latency: 3.13s
total cost (USD): 0.0000
trace log: eval_trace_13.jsonl
```

### Earlier Measured Eval Runs (2026-12-25)
- **LLM planner (`openai/gpt-oss-120b` via Groq):** `36/40` attempted (stopped after 3 consecutive RPD `100/100` failures at `#34–#36`), `15/36` task success, `0` constraint violations, `3` AI call failures, `2.7` avg tool calls, `19.97s` avg latency (includes ~200s retry waits on `#34–#36`), `$0.0000` cost.
- **Offline rules planner:** `40` intents, `34/40` task success, `0` constraint violations, `4.7` avg tool calls, `1.32s` avg latency, `$0.0000` cost.

## 6. Known Limits

- **Groq daily limit:** Free-tier Groq keys cap `openai/gpt-oss-20b` / `openai/gpt-oss-120b` at **100 requests per day (RPD)**, which can pause chat or halt full 40-intent evals mid-run. Leaving `LLM_API_KEY` blank switches to the offline rule-based planner.
- **Render free-tier sleep:** Render free Web Services spin down after ~15 minutes of inactivity; the first request after sleep takes ~30–60s to wake up, and in-memory chat history (`sessions`) is lost on restart/sleep (users, carts, and orders remain in PostgreSQL/Neon).
- **Neon free-tier cold start:** Suspended Neon computes can take several seconds to wake; `connect_timeout` is set to `15` seconds to reduce false `503` responses.
- **Simulation only:** No real food orders, deliveries, or payments; ETA and tracking states are simulated.
- **External MCP trust boundary:** Without `REQUIRE_HUMAN_APPROVAL=true` + `/approve.html`, the server cannot verify that an external MCP client's human user actually approved a preview or large-order confirmation.
- **Cost reporting:** `total cost (USD)` reports `0.0000` unless `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` are set in `.env`.

## 7. AI Usage Log

- **Claude** and **Antigravity** assisted with writing, refactoring, testing, and debugging the application code, deployment readiness checks, secret scanning, and documentation (`README.md`, `ARCHITECTURE.md`).
- All reported test counts, evaluation metrics, feature statuses, endpoints, and schema details in this repo were checked against the codebase and trace files in this workspace.
