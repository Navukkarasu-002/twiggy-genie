# Testing All 8 Twiggy Genie MCP Tools in MCP Inspector

Twiggy Genie exposes a Streamable HTTP MCP endpoint at `http://localhost:8000/mcp` with 8 tools backed by PostgreSQL + `twiggy.core`.

## Prerequisites

1. Start PostgreSQL (`docker compose up -d` from the repo root).
2. Start the backend from `backend/`:
   ```bash
   uvicorn twiggy.web:app --host 127.0.0.1 --port 8000
   ```
3. Node.js installed (for `npx`).

## Step 1 — Get a Bearer token

Option A: Create an eval test account (works cleanly for API/MCP testing):

```bash
curl -s -X POST http://127.0.0.1:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","city":"Chennai","allergens":["peanut"],"budget":800,"address":"10 Marina Beach Rd"}'
```

Option B: Sign up a normal account via `POST /auth/signup` (or the frontend at `http://localhost:3000`).

Copy the returned `token` value.

## Step 2 — Launch MCP Inspector

```bash
npx @modelcontextprotocol/inspector
```

In the Inspector UI (opens in your browser):
- **Transport Type:** `Streamable HTTP`
- **URL:** `http://127.0.0.1:8000/mcp`
- **Headers / Authentication:** add header `Authorization` with value `Bearer <YOUR_TOKEN>`
- Click **Connect**, then go to the **Tools** tab and click **List Tools**.

Confirm all 8 tools appear:
1. `search_restaurants`
2. `get_menu`
3. `add_to_cart`
4. `view_cart`
5. `preview_order`
6. `place_order`
7. `track_order`
8. `cancel_order`

## Step 3 — Test each tool in order

### 1. `search_restaurants`
```json
{
  "dish": "biryani",
  "veg_only": true,
  "max_price": 500
}
```
- **Expect:** Up to 5 open restaurants in your profile's city (`Chennai`) with only safe dishes (no `peanut`, only `veg`). Notice restaurant `description` is never returned (prompt-injection guardrail).
- Save one `id` as `<RESTAURANT_ID>` and one dish `id` as `<DISH_ID>`.

### 2. `get_menu`
```json
{
  "restaurant_id": "<RESTAURANT_ID>"
}
```
- **Expect:** Restaurant metadata and only safe dishes matching your diet/allergens.

### 3. `add_to_cart`
```json
{
  "dish_id": "<DISH_ID>",
  "quantity": 1,
  "set_quantity": false
}
```
- **Expect:** Updated cart with `items` and `total`.
- **Optional guardrail check:** Try adding a dish that contains `peanut` or is `nonveg`, or from a second restaurant — expect an error refusal.

### 4. `view_cart`
```json
{}
```
- **Expect:** Same `items` and `total` currently stored in PostgreSQL.

### 5. `preview_order`
```json
{
  "confirm_large": false
}
```
- **Expect:** Returns `confirmation_id` (random, 5-minute expiry, single-use, tied to user & exact cart).
- If `total > 2000`, `needs_large_confirmation` is `true` and `confirmation_id` is `null` until you call again with `{"confirm_large": true}`.
- Save `confirmation_id` as `<CONFIRMATION_ID>`.

### 6. `place_order`
```json
{
  "confirmation_id": "<CONFIRMATION_ID>"
}
```
- **If `REQUIRE_HUMAN_APPROVAL=true`:** The call will return `"waiting for your approval..."`. Open `http://localhost:3000/approve.html`, sign in with your account email/password, approve the pending receipt, then re-run `place_order` with the same `<CONFIRMATION_ID>`.
- **If `REQUIRE_HUMAN_APPROVAL=false`:** Immediately places the order.
- **Expect:** `{ "order_id": <ORDER_ID>, "total": ..., "status": "PLACED" }`.
- **Optional guardrail check:** Call `place_order` again with the same `<CONFIRMATION_ID>` — expect refusal (single-use token).

### 7. `track_order`
```json
{
  "order_id": "<ORDER_ID>"
}
```
- **Expect:** `{ "order_id": <ORDER_ID>, "total": ..., "status": "PLACED" | "ACCEPTED" | ... }`. Status advances automatically every `SIM_STEP_SECONDS` (default 20s).

### 8. `cancel_order`
```json
{
  "order_id": "<ORDER_ID>"
}
```
- **Expect:** `{ "order_id": <ORDER_ID>, "total": ..., "status": "CANCELLED" }` while order is still `PLACED` or `ACCEPTED`.
- After `PREPARING`, expect refusal (`too late to cancel`).
