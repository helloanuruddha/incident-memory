from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from app.db import pool
from app.memory.facts import FactChange, _apply


@pytest.fixture
def new_team(client):
    """Makes teams with unique names, and removes their data after the test."""
    teams = []

    def make():
        teams.append(f"test-{uuid4()}")
        return teams[-1]

    yield make
    with pool.connection() as conn:
        for team in teams:
            conn.execute("DELETE FROM facts WHERE team_id = %s", [team])
            conn.execute("DELETE FROM sessions WHERE team_id = %s", [team])


@pytest.fixture
def team(new_team):
    return new_team()


def change(action, value=None, attribute="runtime"):
    return {"action": action, "subject": "payments-api", "attribute": attribute, "value": value}


def say(client, fake_llm, team, message, *changes):
    """Send a message in a NEW session. The fake LLM finds the given changes in it."""
    fake_llm.json_reply = {"changes": list(changes)}
    session = client.post("/sessions", json={"team_id": team}).json()["session_id"]
    response = client.post(f"/sessions/{session}/chat", json={"message": message})
    assert response.status_code == 200
    return response.json()


def current(client, team):
    return [(f["attribute"], f["value"]) for f in client.get(f"/teams/{team}/facts").json()]


def history(team):
    """All rows for a team, oldest first, as (value, is_current)."""
    with pool.connection() as conn:
        return conn.execute(
            "SELECT value, valid_to IS NULL FROM facts WHERE team_id = %s ORDER BY id", [team]
        ).fetchall()


def test_update_reaches_a_third_session(client, fake_llm, team):
    say(client, fake_llm, team, "payments-api runs on Cloud Run", change("add", "Cloud Run"))
    say(client, fake_llm, team, "we moved payments-api to GKE", change("update", "GKE"))
    body = say(client, fake_llm, team, "where does payments-api run?")

    assert "payments-api | runtime | GKE" in fake_llm.instructions[-1]
    assert "Cloud Run" not in fake_llm.instructions[-1]
    assert [f["value"] for f in body["memories_used"]["facts"]] == ["GKE"]
    assert history(team) == [("Cloud Run", False), ("GKE", True)]


def test_delete_ends_the_fact_but_keeps_history(client, fake_llm, team):
    say(client, fake_llm, team, "payments-api runs on GKE", change("add", "GKE"))
    say(client, fake_llm, team, "forget where payments-api runs", change("delete"))
    assert current(client, team) == []
    assert history(team) == [("GKE", False)]


def test_ignore_changes_nothing(client, fake_llm, team):
    say(client, fake_llm, team, "thanks!", change("ignore", "GKE"))
    assert history(team) == []


def test_add_on_an_existing_fact_acts_as_update(client, fake_llm, team):
    say(client, fake_llm, team, "it runs on Cloud Run", change("add", "Cloud Run"))
    say(client, fake_llm, team, "it runs on GKE", change("add", "GKE"))
    assert history(team) == [("Cloud Run", False), ("GKE", True)]


def test_same_value_adds_no_new_row(client, fake_llm, team):
    for _ in range(2):
        say(client, fake_llm, team, "it runs on GKE", change("add", "GKE"))
    assert history(team) == [("GKE", True)]


def test_invalid_json_is_retried_once(client, fake_llm, team):
    fake_llm.json_failures = 1
    say(client, fake_llm, team, "it runs on GKE", change("add", "GKE"))
    assert current(client, team) == [("runtime", "GKE")]


def test_chat_works_when_the_writer_fails(client, fake_llm, team):
    fake_llm.json_failures = 2
    assert say(client, fake_llm, team, "it runs on GKE", change("add", "GKE"))["reply"]
    assert history(team) == []


def message_ids(team, count):
    with pool.connection() as conn:
        (session,) = conn.execute("INSERT INTO sessions (team_id) VALUES (%s) RETURNING id", [team]).fetchone()
        return [
            conn.execute(
                "INSERT INTO messages (session_id, team_id, role, content) VALUES (%s, %s, 'user', 'x') RETURNING id",
                [session, team],
            ).fetchone()[0]
            for _ in range(count)
        ]


def test_late_older_message_does_not_replace_a_newer_fact(client, team):
    older, newer = message_ids(team, 2)
    _apply(team, newer, [FactChange(**change("add", "GKE"))])
    _apply(team, older, [FactChange(**change("add", "Cloud Run"))])
    assert history(team) == [("GKE", True)]


def test_writes_at_the_same_time_leave_one_current_value(client, team):
    ids = message_ids(team, 4)
    with ThreadPoolExecutor(4) as threads:
        list(threads.map(lambda i: _apply(team, i, [FactChange(**change("add", f"value-{i}"))]), ids))
    assert [value for value, is_current in history(team) if is_current] == [f"value-{ids[-1]}"]


def test_teams_cannot_read_or_delete_each_others_facts(client, fake_llm, new_team):
    team_a, team_b = new_team(), new_team()
    say(client, fake_llm, team_a, "it runs on GKE", change("add", "GKE"))
    fact_id = client.get(f"/teams/{team_a}/facts").json()[0]["id"]

    assert current(client, team_b) == []
    assert say(client, fake_llm, team_b, "where does it run?")["memories_used"]["facts"] == []
    assert "GKE" not in fake_llm.instructions[-1]
    assert client.delete(f"/teams/{team_b}/facts/{fact_id}").status_code == 404
    assert current(client, team_a) == [("runtime", "GKE")]


def test_delete_endpoint_removes_all_versions(client, fake_llm, team):
    say(client, fake_llm, team, "x", change("add", "Cloud Run"), change("add", "team-pay", "owner"))
    say(client, fake_llm, team, "x", change("update", "GKE"))
    fact_id = next(f["id"] for f in client.get(f"/teams/{team}/facts").json() if f["attribute"] == "runtime")
    assert client.delete(f"/teams/{team}/facts/{fact_id}").status_code == 204
    assert history(team) == [("team-pay", True)]
