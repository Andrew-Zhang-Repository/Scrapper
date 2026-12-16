from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg2

from agent_harness.config import settings

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"

 
def connect():
    return psycopg2.connect(host = settings.db_host, database = settings.db_name, user = settings.db_user, password = settings.db_password.get_secret_value(), port = settings.db_port)


def ensure_tracking_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    conn.commit()


def applied(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT filename FROM schema_migrations")
        return {row[0] for row in cur.fetchall()}


def pending(conn) -> list[Path]:
    done = applied(conn)
    return [p for p in sorted(MIGRATIONS_DIR.glob("*.sql")) if p.name not in done]


def apply(conn, path: Path) -> None:
    with conn.cursor() as cur:
        cur.execute(path.read_text(encoding="utf-8"))
        cur.execute(
            "INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,)
        )
    conn.commit()


# Check trackikng table using applied func, if not done run the schema if done show that jobs finished.
def main() -> int:
    if not MIGRATIONS_DIR.is_dir():
        sys.exit(f"migrations directory not found: {MIGRATIONS_DIR}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    conn = connect()
    try:
        ensure_tracking_table(conn)
        done = applied(conn)
        files = sorted(MIGRATIONS_DIR.glob("*.sql"))

        if args.status:
            for path in files:
                state = "applied" if path.name in done else "pending"
                print(f"{path.name:<40} {state}")
            return 0

        todo = [p for p in files if p.name not in done]
        if not todo:
            print("0 pending")
            return 0

        for path in todo:
            print(f"applying {path.name} ... ", end="", flush=True)
            apply(conn, path)
            print("ok")
        print(f"{len(todo)} applied, 0 pending")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())