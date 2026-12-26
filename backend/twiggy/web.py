"""Web entrypoint combining REST API, Genie chat, SSE streaming, CORS, and MCP server.

Run (from backend/):
    uvicorn twiggy.web:app --reload --port 8000
"""
import asyncio
import json
import os

from fastapi import Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from . import core, schemas as S
from .agent import chat, chat_stream, planner_mode
from .config import CITIES, get_cors_origin_regex, get_cors_origins, get_sim_step_seconds
from .server import app, run, user

mount = app.router.routes.pop()  # keep the /mcp catch-all mount last
sessions: dict[int, dict] = {}
TERMINAL_ORDER_STATUSES = {"DELIVERED", "CANCELLED"}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_origin_regex=get_cors_origin_regex(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    allow_headers=["*"],
    max_age=600,
)


def who(auth_header: str, city: str) -> dict:
    if auth_header and auth_header.strip():
        return user(auth_header)
    return {"diet": "nonveg", "allergens": [], "city": city if city in CITIES else "Chennai"}


@app.get("/api/browse", response_model=S.BrowseResponse, tags=["Legacy API"])
def browse(city: str = "Chennai", authorization: str = Header("")):
    u = who(authorization, city)
    return run(core.list_restaurants, u=u, city=u["city"])


@app.get("/api/menu/{rid}", response_model=S.Menu, tags=["Legacy API"])
def menu(rid: str, city: str = "Chennai", authorization: str = Header("")):
    return run(core.get_menu, who(authorization, city), rid)


@app.get("/api/me", response_model=S.UserProfileResponse, tags=["Auth"])
def me(authorization: str = Header("")):
    return user(authorization)


def _friendly_error_name(exc: BaseException) -> str:
    """Unwrap anyio ExceptionGroup wrappers so the UI shows the underlying error type."""
    cur = exc
    while isinstance(cur, BaseExceptionGroup) and cur.exceptions:
        cur = cur.exceptions[0]
    return type(cur).__name__


def _mcp_url(request: Request) -> str:
    explicit = os.getenv("MCP_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    port = os.getenv("PORT", "").strip()
    if port:
        return f"http://127.0.0.1:{port}/mcp"
    return str(request.base_url).rstrip("/") + "/mcp"


@app.post("/api/chat", response_model=S.ChatResponse, tags=["Genie AI"])
async def genie(m: S.ChatRequest, request: Request, authorization: str = Header("")):
    u = user(authorization)
    s = sessions.setdefault(u["id"], {"history": [], "state": {}})
    s["history"].append({"role": "user", "content": m.message})
    mode = planner_mode()
    try:
        mcp_url = _mcp_url(request)
        reply, trace = await chat(mcp_url, authorization.removeprefix("Bearer ").strip(), s["history"], s["state"])
    except Exception as e:
        reply, trace = f"Genie could not reply ({_friendly_error_name(e)}). Try again.", []
    s["history"].append({"role": "assistant", "content": reply})
    return {"reply": reply, "tools": trace, "mode": mode}


@app.post("/api/chat/stream", tags=["Genie AI"])
async def genie_stream(m: S.ChatRequest, request: Request, authorization: str = Header("")):
    u = user(authorization)
    raw_token = authorization.removeprefix("Bearer ").strip()
    s = sessions.setdefault(u["id"], {"history": [], "state": {}})
    s["history"].append({"role": "user", "content": m.message})
    mcp_url = _mcp_url(request)

    async def event_source():
        final_reply = ""
        try:
            async for kind, data in chat_stream(mcp_url, raw_token, s["history"], s["state"]):
                if kind == "done":
                    final_reply = data["reply"]
                yield _sse(kind, data)
            s["history"].append({"role": "assistant", "content": final_reply})
        except Exception as e:
            err_msg = f"Genie could not reply ({_friendly_error_name(e)}). Try again."
            s["history"].append({"role": "assistant", "content": err_msg})
            yield _sse("error", {"message": err_msg})

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/orders/{order_id}/events", tags=["Orders"])
async def order_events(
    order_id: int,
    request: Request,
    token: str = Query(default=""),
    authorization: str = Header(""),
):
    auth_header = authorization if authorization and authorization.strip() else (f"Bearer {token}" if token else "")
    u = user(auth_header)
    initial = run(core.track_order, u, order_id)
    interval = max(0.25, min(1.0, get_sim_step_seconds() / 10.0))

    async def event_source():
        last_sig = (initial["status"], len(initial.get("tracking", [])))
        yield _sse("order", initial)
        if initial["status"] in TERMINAL_ORDER_STATUSES:
            return
        while True:
            if await request.is_disconnected():
                return
            await asyncio.sleep(interval)
            try:
                snap = core.track_order(u, order_id)
            except Exception as e:
                yield _sse("error", {"message": str(e)})
                return
            sig = (snap["status"], len(snap.get("tracking", [])))
            if sig != last_sig:
                last_sig = sig
                yield _sse("order", snap)
                if snap["status"] in TERMINAL_ORDER_STATUSES:
                    return
            else:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/approval/pending", tags=["Approval"])
def approval_pending(body: dict):
    return run(core.pending_approval, str(body.get("email", "")), str(body.get("password", "")))


@app.post("/api/approval/approve", tags=["Approval"])
def approval_approve(body: dict):
    return run(core.approve, str(body.get("email", "")), str(body.get("password", "")),
               str(body.get("confirmation_id", "")))


app.router.routes.append(mount)
