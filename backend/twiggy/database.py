"""SQLAlchemy 2.0 ORM database engine, session management, and schema initialization."""
import json
import threading
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import ROOT, get_database_url


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


_lock = threading.RLock()
_engines: dict[str, Engine] = {}
_session_factories: dict[str, sessionmaker[Session]] = {}
_initialized_urls: set[str] = set()


def get_engine(url: str | None = None) -> Engine:
    """Create or reuse a pooled SQLAlchemy engine for the configured PostgreSQL URL."""
    resolved = url or get_database_url()
    with _lock:
        engine = _engines.get(resolved)
        if engine is None:
            engine = create_engine(
                resolved,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                connect_args={"connect_timeout": 15},
                future=True,
            )
            _engines[resolved] = engine
            _session_factories[resolved] = sessionmaker(
                bind=engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
                future=True,
            )
        return engine


def reset_engine_cache() -> None:
    """Dispose cached engines (useful in tests when DATABASE_URL changes)."""
    with _lock:
        for engine in _engines.values():
            engine.dispose()
        _engines.clear()
        _session_factories.clear()
        _initialized_urls.clear()


def _get_session_factory(url: str | None = None) -> sessionmaker[Session]:
    resolved = url or get_database_url()
    get_engine(resolved)
    return _session_factories[resolved]


def ensure_initialized(url: str | None = None, seed: bool = True) -> None:
    """Ensure all PostgreSQL tables exist (and optionally seed catalog data if empty)."""
    from . import models  # noqa: F401 - register ORM models on Base.metadata

    resolved = url or get_database_url()
    if resolved in _initialized_urls:
        return
    engine = get_engine(resolved)
    with _lock:
        if resolved in _initialized_urls:
            return
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(727001)"))
            Base.metadata.create_all(bind=conn)
            if seed:
                _seed_catalog_on_connection(conn)
        _initialized_urls.add(resolved)


def _seed_catalog_on_connection(conn) -> None:
    """Idempotently load restaurants.json and dishes.json into PostgreSQL if tables are empty."""
    from .models import Dish, Restaurant

    rest_count = conn.execute(text("SELECT COUNT(*) FROM restaurants")).scalar_one()
    dish_count = conn.execute(text("SELECT COUNT(*) FROM dishes")).scalar_one()
    if rest_count > 0 and dish_count > 0:
        return

    restaurants = json.loads((ROOT / "data" / "restaurants.json").read_text(encoding="utf-8"))
    dishes = json.loads((ROOT / "data" / "dishes.json").read_text(encoding="utf-8"))

    if rest_count == 0:
        conn.execute(
            Restaurant.__table__.insert(),
            [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "city": r["city"],
                    "cuisine": r["cuisine"],
                    "description": r.get("description", ""),
                    "lat": r["lat"],
                    "lng": r["lng"],
                    "rating": r["rating"],
                    "open_hours": r.get("open_hours", "10:00-23:00"),
                    "is_open": bool(r["is_open"]),
                    "price_band": int(r.get("price_band", 2)),
                }
                for r in restaurants
            ],
        )

    if dish_count == 0:
        conn.execute(
            Dish.__table__.insert(),
            [
                {
                    "id": d["id"],
                    "restaurant_id": d["restaurant_id"],
                    "name": d["name"],
                    "veg_type": d["veg_type"],
                    "jain_friendly": bool(d.get("jain_friendly", False)),
                    "spice_level": int(d["spice_level"]),
                    "allergens": list(d.get("allergens", [])),
                    "price": int(d["price"]),
                    "prep_minutes": int(d["prep_minutes"]),
                    "rating": float(d["rating"]),
                }
                for d in dishes
            ],
        )


def init_db(seed: bool = True, url: str | None = None) -> dict[str, int]:
    """Explicitly initialize schema and seed catalog data, returning row counts."""
    from . import models  # noqa: F401

    resolved = url or get_database_url()
    with _lock:
        _initialized_urls.discard(resolved)
    ensure_initialized(resolved, seed=seed)
    engine = get_engine(resolved)
    with engine.connect() as conn:
        return {
            "restaurants": conn.execute(text("SELECT COUNT(*) FROM restaurants")).scalar_one(),
            "dishes": conn.execute(text("SELECT COUNT(*) FROM dishes")).scalar_one(),
            "users": conn.execute(text("SELECT COUNT(*) FROM users")).scalar_one(),
            "carts": conn.execute(text("SELECT COUNT(*) FROM carts")).scalar_one(),
            "orders": conn.execute(text("SELECT COUNT(*) FROM orders")).scalar_one(),
        }


def check_connection() -> bool:
    """Verify live PostgreSQL connectivity."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


@contextmanager
def session_scope(seed: bool = True) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope (commits on success, rolls back on error)."""
    url = get_database_url()
    ensure_initialized(url, seed=seed)
    factory = _get_session_factory(url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    with session_scope() as session:
        yield session
