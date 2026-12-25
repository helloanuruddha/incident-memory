"""Shared pool of database connections."""

from psycopg_pool import ConnectionPool

from app.config import DATABASE_URL

pool = ConnectionPool(
    DATABASE_URL,
    min_size=1,
    max_size=5,
    # Neon sleeps when idle and drops connections. Test each one before using it.
    check=ConnectionPool.check_connection,
    open=False,  # opened when the app starts, in main.py
)
