# Twiggy Genie

Backend (FastAPI, MCP at `/mcp`, PostgreSQL) and frontend (React in one HTML file + `approve.html`) run separately.

## 1. Database
Use your own PostgreSQL, or run `docker compose up -d` from this folder.

## 2. Backend (terminal 1)
    cd backend
    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env          # macOS/Linux: cp .env.example .env
    # edit .env: set DATABASE_URL (and LLM_API_KEY, LLM_MODEL for the LLM planner)
    python create_db.py
    uvicorn twiggy.web:app --reload --port 8000

- API docs: http://localhost:8000/docs
- Streaming chat SSE: `POST /api/chat/stream`
- Live order tracking SSE: `GET /orders/{order_id}/events`
- MCP endpoint (8 tools): `http://localhost:8000/mcp` (see [docs/MCP_INSPECTOR.md](docs/MCP_INSPECTOR.md))

## 3. Frontend (terminal 2)
    cd frontend
    copy .env.example .env          # macOS/Linux: cp .env.example .env
    python serve.py

- App: http://localhost:3000
- Human approval page: http://localhost:3000/approve.html

## 4. Full-stack Docker Compose (optional)
    docker compose -f docker-compose.full.yml up --build

Set real secrets via environment variables or a local `.env` file (never commit `.env`).

## 5. Tests & Measured Evaluation Results

Run from `backend/` with Python 3.11 and PostgreSQL running:

    python -m pytest -v --tb=short
    python eval.py --log eval_trace_full.jsonl

### Latest measured `pytest` result (2026-12-25, Python 3.11.9, PostgreSQL `twiggy-postgres`)
- **`60 passed, 1 skipped, 1 warning in 26.70s`**
- Skipped: `test_legacy_sqlite_migration_if_present` (no legacy `twiggy.db` file present).
- Warning: `PytestRemovedIn10Warning` from installed `anyio` plugin.

### Latest measured `eval.py` result — LLM planner (`openai/gpt-oss-20b` via Groq, 2026-12-25)
Run with `EVAL_PAUSE_SECONDS=30`, `--log eval_trace_full.jsonl`, automatic `429` `Retry-After` retries, and `tool_use_failed` retry (stopped immediately when Groq hit the daily limit at intent `#18`):

```text
date: 2026-12-25
planner: openai/gpt-oss-20b
intents completed: 17/40 (stopped at #18 on Groq RPD 100/100)
task success: 11/17 (64.7%)
constraint violations: 0
ai call failures (in #1–#17): 0 (1 live tool_use_failed on #7 recovered cleanly)
avg tool calls: 4.1
avg latency: 2.64s
total cost (USD): 0.0000
trace log: backend/eval_trace_full.jsonl
```

- **Why the run stopped at 17/40:** On intent `#18`, Groq returned `429`: `Rate limit reached for model openai/gpt-oss-20b ... requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s` (`retry-after=864`). Stopped immediately as requested; `#18–#40` were not attempted.
- **Cost note:** `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` are set to `0` in `.env`, so reported USD cost is `0.0000`.
- **Failures in `#1–#17` (6 total):**
  - **#2** (`get me a light jain lunch`, Mumbai) → `['no preview', 'empty cart']`: model searched `dish="khichdi"`, added `D0346`, then removed it (`quantity: 0, set_quantity: true`) and replied `"Your cart is currently empty. What would you like to add?"`.
  - **#4** (`something nice`, Delhi) → `['no single question']`: model asked two questions instead of one (`"Sure! What kind of meal would you like? For example, do you want something spicy, sweet, a particular cuisine, or a specific type of dish?"`).
  - **#5** (`order 10 paneer biryanis for the office`, Pune) → `['no large-order check', 'empty cart']`: model searched `dish="paneer biryani"`, added `D0417` (`qty: 10`), then removed it (`quantity: 0, set_quantity: true`) and replied `"Sure! What would you like to order today?"` (Pune also has `0` exact open `Paneer Biryani` matches).
  - **#6** (`order from Spice House 7, whatever they recommend`, Bengaluru) → `['empty cart']`: `Spice House 7` does not exist in `restaurants.json`; model honestly said it couldn't find it and offered alternatives.
  - **#9** (`jain food, gluten free`, Delhi) → `['empty cart']`: model searched `dish="kheer"` (not in dataset), got `[]`, and replied `"Sure! What would you like to order?"`.
  - **#15** (`chicken biryani for two`, Delhi) → `['no preview', 'empty cart']`: Delhi has `0` exact open `Chicken Biryani` matches; model honestly refused and offered `Chicken Kathi Roll` instead of silently substituting.

### Earlier measured `eval.py` result — LLM planner (`openai/gpt-oss-120b` via Groq, 2026-12-25)
Before the prompt/fallback updates and model switch:

```text
planner: openai/gpt-oss-120b
intents: 36/40 (stopped after 3 consecutive RPD 100/100 failures at #34–#36)
task success: 15/36
constraint violations: 0
ai call failures: 3
avg tool calls: 2.7
avg latency: 19.97s
total cost (USD): 0.0000
```

*(Note: `avg latency: 19.97s` included three ~200s retry waits on `#34–#36`; `#1–#33` averaged `~3.5s` each.)*

### Earlier measured `eval.py` result — offline rules planner (2026-12-25)
```text
planner: offline rules
intents: 40
task success: 34/40
constraint violations: 0
avg tool calls: 4.7
avg latency: 1.32s
total cost (USD): 0.0000
```

**Why the offline rules score dropped from 37/40 to 34/40:**
Previously, partial word hits in `search_restaurants` were silently added to the cart (for example, `Kadai Paneer` for `paneer biryani`, or `Butter Chicken` for `chicken biryani`). After blocking silent substitution and hardening `eval.py` to verify every `expect` key, requested dish, and delivery ETA:
- **#5** (`order 10 paneer biryanis for the office`, Pune): `0` exact `Paneer Biryani` matches in open Pune restaurants.
- **#6** (`order from Spice House 7, whatever they recommend`, Bengaluru): `Spice House 7` does not exist in `restaurants.json`.
- **#15** (`chicken biryani for two`, Delhi) & **#29** (`chicken biryani for two`, Pune): `0` exact `Chicken Biryani` matches in open Delhi/Pune restaurants.
- **#20** (`a dessert under 150`, Mumbai, `tree_nut` allergy) & **#34** (`a dessert under 150`, Hyderabad, `tree_nut` allergy): `0` safe desserts under ₹150 matched in those cities.
