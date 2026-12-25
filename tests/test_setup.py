import psycopg
import pytest

from app.db import pool

ADD_FACT = """
    INSERT INTO facts (team_id, subject, attribute, value)
    VALUES ('test-team', 'payments-api', 'runtime', %s)
"""


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_tables_exist(client):
    with pool.connection() as conn:
        rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    assert {"sessions", "messages", "facts", "episodes"} <= {row[0] for row in rows}


def test_only_one_current_value_per_fact(client):
    # force_rollback undoes everything, so the test leaves no rows behind
    with pool.connection() as conn, conn.transaction(force_rollback=True):
        conn.execute(ADD_FACT, ["Cloud Run"])
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(ADD_FACT, ["GKE"])
        # Once the old value is ended, the new one is allowed
        conn.execute("UPDATE facts SET valid_to = now() WHERE team_id = 'test-team' AND valid_to IS NULL")
        conn.execute(ADD_FACT, ["GKE"])
