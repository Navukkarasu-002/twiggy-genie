"""Application configuration loaded from environment variables (.env)."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

# Load backend/.env without overriding explicitly set environment variables (e.g. tests, Docker).
load_dotenv(ENV_FILE, override=False)

CITIES = {
    "Bengaluru": (12.97, 77.59),
    "Mumbai": (19.08, 72.88),
    "Delhi": (28.61, 77.21),
    "Hyderabad": (17.39, 78.49),
    "Chennai": (13.08, 80.27),
    "Pune": (18.52, 73.86),
}
DIETS = {
    "veg": {"veg"},
    "jain": {"veg"},
    "eggetarian": {"veg", "egg"},
    "nonveg": {"veg", "egg", "nonveg"},
}
ALIASES = {
    "peanuts": "peanut",
    "nuts": "tree_nut",
    "tree nut": "tree_nut",
    "milk": "dairy",
    "eggs": "egg",
    "wheat": "gluten",
}
STATUSES = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
ORDER_STATUSES = STATUSES + ["CANCELLED"]


def get_database_url() -> str:
    """Return a normalized SQLAlchemy psycopg3 PostgreSQL URL from environment variables."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy backend/.env.example to backend/.env "
            "and configure your PostgreSQL connection string."
        )
    if url.startswith("sqlite"):
        raise RuntimeError(
            "SQLite URLs are no longer supported. Configure DATABASE_URL to use "
            "PostgreSQL (postgresql+psycopg://USER:PASSWORD@HOST:PORT/DBNAME)."
        )
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError(
            f"Unsupported database scheme in DATABASE_URL. Expected postgresql+psycopg:// (got: {url.split('://', 1)[0]}://)."
        )
    return url


def get_raw_psycopg_url() -> str:
    """Return a plain postgresql:// DSN suitable for direct psycopg.connect() calls."""
    url = get_database_url()
    return "postgresql://" + url[len("postgresql+psycopg://"):]


def get_cors_origins() -> list[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    cleaned: list[str] = []
    for entry in raw.split(","):
        origin = entry.strip().strip("\"'").strip().rstrip("/")
        if origin and origin != "*" and origin not in cleaned:
            cleaned.append(origin)
    return cleaned


def get_cors_origin_regex() -> str | None:
    val = os.getenv("CORS_ORIGIN_REGEX", r"http://(localhost|127\.0\.0\.1):\d+").strip()
    return val or None


def get_approval_url() -> str:
    """Return the human-approval page URL, preferring APPROVAL_URL then a deployed HTTPS CORS origin."""
    explicit = os.getenv("APPROVAL_URL", "").strip()
    if explicit:
        return explicit
    for origin in get_cors_origins():
        low = origin.lower()
        if low.startswith("https://") and "localhost" not in low and "127.0.0.1" not in low:
            return origin.rstrip("/") + "/approve.html"
    return "http://localhost:3000/approve.html"


def get_sim_step_seconds() -> float:
    try:
        val = float(os.getenv("SIM_STEP_SECONDS", "20"))
        return val if val > 0 else 20.0
    except ValueError:
        return 20.0


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY", "").strip() and os.getenv("LLM_MODEL", "").strip())
