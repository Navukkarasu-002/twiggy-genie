"""Serve the React frontend and expose API_BASE_URL from frontend/.env via /config.js.

Usage (from frontend/):
    python serve.py
"""
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


load_env(ROOT / ".env")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
PORT = int(os.getenv("PORT") or os.getenv("FRONTEND_PORT", "3000"))
HOST = os.getenv("FRONTEND_HOST", "127.0.0.1")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/config.js":
            payload = f"window.__TWIGGY_CONFIG__ = {json.dumps({'API_BASE_URL': API_BASE_URL})};\n".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


if __name__ == "__main__":
    print(f"Serving Twiggy Genie frontend on http://{HOST}:{PORT} (API: {API_BASE_URL})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
