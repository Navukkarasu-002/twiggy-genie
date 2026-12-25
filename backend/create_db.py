"""Initialize the PostgreSQL database, create all SQLAlchemy tables, and seed catalog data.

Usage (from backend/):
    python create_db.py
"""
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from twiggy.config import get_raw_psycopg_url
from twiggy.database import init_db


def main() -> None:
    raw_url = get_raw_psycopg_url()
    info = conninfo_to_dict(raw_url)
    dbname = info.get("dbname")
    if not dbname:
        raise RuntimeError("DATABASE_URL must specify a database name.")

    admin_url = make_conninfo(raw_url, dbname="postgres")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
            print(f"Created PostgreSQL database '{dbname}'.")
        else:
            print(f"PostgreSQL database '{dbname}' already exists.")

    counts = init_db(seed=True)
    print(f"Database '{dbname}' schema and seed data are ready:")
    for table, count in counts.items():
        print(f"  - {table}: {count} rows")


if __name__ == "__main__":
    main()
