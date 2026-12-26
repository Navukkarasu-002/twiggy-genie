"""Regression tests for production CORS preflight handling and origin normalization."""
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from twiggy import config, web

PROD_ORIGIN = "https://twiggy-genie-frontend-sjru.onrender.com"


@pytest.fixture
def prod_cors_client(monkeypatch):
    """Wrap web.app's real router in CORSMiddleware with production CORS env vars (no shared app mutation)."""
    monkeypatch.setenv("CORS_ORIGINS", PROD_ORIGIN)
    monkeypatch.setenv("CORS_ORIGIN_REGEX", "")

    wrapped = CORSMiddleware(
        app=web.app.router,
        allow_origins=config.get_cors_origins(),
        allow_origin_regex=config.get_cors_origin_regex(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=["*"],
        max_age=600,
    )
    return TestClient(wrapped)


def test_web_app_registers_cors_with_safe_defaults():
    cors_mw = [m for m in web.app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_mw) == 1
    opts = cors_mw[0].kwargs
    assert opts["allow_credentials"] is True
    assert "*" not in (opts["allow_origins"] or [])
    for m in ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"):
        assert m in opts["allow_methods"]
    assert opts["max_age"] == 600


def test_get_cors_origins_strips_whitespace_quotes_trailing_slash_and_wildcard(monkeypatch):
    monkeypatch.setenv(
        "CORS_ORIGINS",
        f' " {PROD_ORIGIN}/ " , *, {PROD_ORIGIN}, http://localhost:3000/ ',
    )
    assert config.get_cors_origins() == [PROD_ORIGIN, "http://localhost:3000"]


@pytest.mark.parametrize(
    "path,method",
    [
        ("/health", "GET"),
        ("/api/me", "GET"),
        ("/restaurants", "GET"),
        ("/cart", "GET"),
        ("/cart", "DELETE"),
        ("/orders", "GET"),
        ("/api/chat/stream", "POST"),
        ("/restaurants", "PUT"),
        ("/restaurants", "PATCH"),
    ],
)
def test_production_origin_preflight_allows_methods_and_auth_headers(prod_cors_client, path, method):
    res = prod_cors_client.options(
        path,
        headers={
            "Origin": PROD_ORIGIN,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization, content-type",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == PROD_ORIGIN
    assert res.headers.get("access-control-allow-origin") != "*"
    assert res.headers.get("access-control-allow-credentials") == "true"
    assert method in (res.headers.get("access-control-allow-methods") or "")
    allow_hdrs = (res.headers.get("access-control-allow-headers") or "").lower()
    assert "authorization" in allow_hdrs
    assert "content-type" in allow_hdrs
    assert res.headers.get("access-control-max-age") == "600"


def test_production_origin_blocks_untrusted_origin_and_keeps_cors_on_401():
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["CORS_ORIGINS"] = PROD_ORIGIN
    env["CORS_ORIGIN_REGEX"] = ""
    code = (
        "from fastapi.testclient import TestClient; "
        "from twiggy.web import app; "
        f"origin = {PROD_ORIGIN!r}; "
        "c = TestClient(app); "
        "bad = c.options('/api/me', headers={'Origin': 'https://evil.example.com', 'Access-Control-Request-Method': 'GET', 'Access-Control-Request-Headers': 'authorization'}); "
        "assert bad.status_code == 400 and bad.headers.get('access-control-allow-origin') is None; "
        "unauth = c.get('/api/me', headers={'Origin': origin}); "
        "assert unauth.status_code == 401; "
        "assert unauth.headers.get('access-control-allow-origin') == origin; "
        "assert unauth.headers.get('access-control-allow-credentials') == 'true'; "
        "opt = c.options('/api/chat/stream', headers={'Origin': origin, 'Access-Control-Request-Method': 'POST', 'Access-Control-Request-Headers': 'authorization,content-type'}); "
        "assert opt.status_code == 200; "
        "assert opt.headers.get('access-control-allow-origin') == origin; "
        "assert opt.headers.get('access-control-max-age') == '600'"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout
