"""Create the tables. Safe to run again: existing tables are kept."""

from pathlib import Path

import psycopg

from app.config import DATABASE_URL

SCHEMA = Path(__file__).parent.parent / "schema.sql"


def create_tables(database_url: str) -> str:
    """Run schema.sql and return the database name."""
    with psycopg.connect(database_url) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        return conn.info.dbname


if __name__ == "__main__":
    print(f"Tables are ready in: {create_tables(DATABASE_URL)}")
