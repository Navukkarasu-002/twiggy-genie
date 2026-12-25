"""Unit tests for SSE streaming endpoints and agent.chat_stream (no PostgreSQL required)."""
import asyncio
import json

from fastapi.testclient import TestClient

from twiggy import agent, web


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        ev, data = "message", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((ev, json.loads(data)))
    return events


def test_chunk_text_preserves_full_reply():
    reply = "Paneer biryani is unavailable under your current limits. Would you like an alternative?"
    chunks = agent._chunk_text(reply, size=20)
    assert len(chunks) > 1
    assert "".join(chunks) == reply


def test_chat_stream_emits_status_tool_token_done(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    class FakeSession:
        async def call_tool(self, tool, args):
            if tool == "view_cart":
                return SimpleNamespace(isError=False, structuredContent={"items": [], "total": 0}, content=[])
            raise AssertionError(f"Unexpected tool: {tool}")

    @asynccontextmanager
    async def fake_session(_url, _token):
        yield FakeSession()

    monkeypatch.setattr(agent, "session", fake_session)
    monkeypatch.setattr(agent, "llm_configured", lambda: False)

    async def run():
        out = []
        async for kind, data in agent.chat_stream("http://test/mcp", "tok", [{"role": "user", "content": "something nice"}], {}):
            out.append((kind, data))
        return out

    events = asyncio.run(run())
    kinds = [k for k, _ in events]
    assert "status" in kinds
    assert "tool" in kinds
    assert "token" in kinds
    assert kinds[-1] == "done"
    done_data = events[-1][1]
    assert done_data["reply"].count("?") == 1
    assert "".join(d["text"] for k, d in events if k == "token") == done_data["reply"]


def test_chat_stream_endpoint_sse_framing_and_auth(monkeypatch):
    client = TestClient(web.app)
    # Unauthorized without token
    assert client.post("/api/chat/stream", json={"message": "hi"}).status_code == 401

    monkeypatch.setattr(web, "user", lambda _h: {"id": 42, "city": "Chennai", "diet": "veg", "allergens": []})

    async def fake_stream(_url, _tok, _hist, _state):
        yield "status", {"message": "Connecting", "mode": "offline_rules"}
        yield "tool", {"tool": "view_cart", "args": {}, "ok": True}
        yield "token", {"text": "Hello "}
        yield "token", {"text": "world!"}
        yield "done", {"reply": "Hello world!", "tools": [{"tool": "view_cart", "args": {}, "ok": True}], "mode": "offline_rules"}

    monkeypatch.setattr(web, "chat_stream", fake_stream)
    web.sessions.pop(42, None)

    with client.stream("POST", "/api/chat/stream", json={"message": "hi"}, headers={"Authorization": "Bearer ok"}) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        body = "".join(r.iter_text())

    parsed = _parse_sse(body)
    assert [k for k, _ in parsed] == ["status", "tool", "token", "token", "done"]
    assert parsed[-1][1]["reply"] == "Hello world!"
    assert web.sessions[42]["history"][-1] == {"role": "assistant", "content": "Hello world!"}


def test_order_events_endpoint_streams_and_closes_on_terminal(monkeypatch):
    client = TestClient(web.app)
    assert client.get("/orders/1/events").status_code == 401

    monkeypatch.setattr(web, "user", lambda _h: {"id": 7, "city": "Chennai", "diet": "veg", "allergens": []})
    monkeypatch.setattr(web, "get_sim_step_seconds", lambda: 1.0)
    snapshots = iter([
        {"order_id": 1, "total": 200, "status": "PLACED", "tracking": [{"status": "PLACED", "note": "Placed", "recorded_at": "t1"}]},
        {"order_id": 1, "total": 200, "status": "DELIVERED", "tracking": [
            {"status": "PLACED", "note": "Placed", "recorded_at": "t1"},
            {"status": "DELIVERED", "note": "Done", "recorded_at": "t2"},
        ]},
    ])
    monkeypatch.setattr(web.core, "track_order", lambda _u, _oid: next(snapshots))

    with client.stream("GET", "/orders/1/events?token=ok") as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        body = "".join(r.iter_text())

    parsed = _parse_sse(body)
    assert [k for k, _ in parsed] == ["order", "order"]
    assert parsed[0][1]["status"] == "PLACED"
    assert parsed[1][1]["status"] == "DELIVERED"
