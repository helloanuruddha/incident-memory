"""Point the whole test run at the test database, before any app code is imported."""

import os
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from psycopg.conninfo import conninfo_to_dict

load_dotenv()


def database_id(url: str) -> tuple:
    """Server + database name. Neon's pooled and direct hosts count as the same server."""
    info = conninfo_to_dict(url)
    return (info.get("host") or "").replace("-pooler", ""), info.get("port") or "5432", info.get("dbname")


test_url = os.environ.get("TEST_DATABASE_URL")
main_url = os.environ.get("DATABASE_URL")

if not test_url:
    pytest.exit("TEST_DATABASE_URL is not set, refusing to run.", returncode=1)
if main_url and database_id(test_url) == database_id(main_url):
    pytest.exit("TEST_DATABASE_URL is the same database as DATABASE_URL, refusing to run.", returncode=1)

os.environ["DATABASE_URL"] = test_url


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    from scripts.init_db import create_tables

    create_tables(test_url)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def new_team(client):
    """Makes teams with unique names, and removes their data after the test."""
    teams = []

    def make():
        teams.append(f"test-{uuid4()}")
        return teams[-1]

    yield make
    from app.db import pool

    with pool.connection() as conn:
        for team in teams:
            conn.execute("DELETE FROM facts WHERE team_id = %s", [team])
            conn.execute("DELETE FROM episodes WHERE team_id = %s", [team])
            conn.execute("DELETE FROM sessions WHERE team_id = %s", [team])


@pytest.fixture
def team(new_team):
    return new_team()


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    """Used by every test automatically, so no test can call the paid API."""
    from app import llm
    from tests.fake_llm import FakeLLM

    fake = FakeLLM()
    for name in ("generate", "generate_json", "embed"):
        monkeypatch.setattr(llm, name, getattr(fake, name))
    return fake
