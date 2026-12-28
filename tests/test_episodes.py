from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config import EMBED_DIM
from app.db import pool
from app.memory import episodes

SAME = [0.1] * EMBED_DIM
OPPOSITE = [-0.1] * EMBED_DIM


def start(client, team):
    return client.post("/sessions", json={"team_id": team}).json()["session_id"]


def say(client, session, message):
    return client.post(f"/sessions/{session}/chat", json={"message": message})


def add_episode(team, title, content="", days_old=0, embedding=SAME):
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO episodes (team_id, title, content, embedding, occurred_at)
            VALUES (%s, %s, %s, %s::vector, now() - make_interval(days => %s))
            """,
            [team, title, content, str(embedding), days_old],
        )


def count_episodes(team):
    with pool.connection() as conn:
        return conn.execute("SELECT count(*) FROM episodes WHERE team_id = %s", [team]).fetchone()[0]


def titles(team, query):
    return [e["title"] for e in episodes.search(team, query)]


def test_closed_incident_is_used_in_a_new_session(client, fake_llm, team):
    session = start(client, team)
    say(client, session, "checkout-api fails with ERR-5021")
    closed = client.post(f"/sessions/{session}/close").json()
    assert "user: checkout-api fails with ERR-5021" in fake_llm.report_prompts[0]
    assert closed["content"] == (
        "Symptoms: Payments failed.\nRoot cause: Too many database connections.\nFix: Raised the limit."
    )

    body = say(client, start(client, team), "have we seen ERR-5021 before?").json()
    assert "Fix: Raised the limit." in fake_llm.instructions[-1]
    assert [e["id"] for e in body["memories_used"]["episodes"]] == [closed["id"]]


def test_closing_twice_saves_one_episode(client, fake_llm, team):
    session = start(client, team)
    say(client, session, "checkout-api is down")
    first = client.post(f"/sessions/{session}/close").json()
    assert client.post(f"/sessions/{session}/close").json() == first
    assert count_episodes(team) == 1
    assert len(fake_llm.report_prompts) == 1  # the second close does not pay for another LLM call


def test_closing_at_the_same_time_saves_one_episode(client, fake_llm, team):
    session = start(client, team)
    say(client, session, "checkout-api is down")
    with ThreadPoolExecutor(3) as threads:
        results = list(threads.map(lambda _: episodes.close_session(session), range(3)))
    assert len({r["id"] for r in results}) == 1
    assert count_episodes(team) == 1


def test_failed_close_can_be_tried_again(client, fake_llm, team):
    session = start(client, team)
    say(client, session, "checkout-api is down")
    fake_llm.fail = True
    assert client.post(f"/sessions/{session}/close").status_code == 502
    fake_llm.fail = False
    assert client.post(f"/sessions/{session}/close").status_code == 200


def test_closed_session_takes_no_new_messages(client, fake_llm, team):
    session = start(client, team)
    say(client, session, "checkout-api is down")
    client.post(f"/sessions/{session}/close")
    assert say(client, session, "one more thing").status_code == 409


def test_empty_session_cannot_be_closed(client, team):
    assert client.post(f"/sessions/{start(client, team)}/close").status_code == 409


def test_exact_error_code_is_found(client, team):
    # Same embedding for all, so only the keyword search can tell them apart
    for code in ("ERR-1001", "ERR-5021", "ERR-7003", "ERR-9004"):
        add_episode(team, f"orders-api returned {code}")
    assert titles(team, "Have we ever seen ERR-5021 before?")[0] == "orders-api returned ERR-5021"


def test_same_meaning_is_found_without_shared_words(client, fake_llm, team):
    fake_llm.vectors["customers cannot pay"] = OPPOSITE
    add_episode(team, "search-api slow")
    add_episode(team, "checkout failing", embedding=OPPOSITE)
    assert titles(team, "customers cannot pay")[0] == "checkout failing"


def test_newer_incident_beats_an_equally_relevant_older_one(client, team):
    add_episode(team, "disk full", "old", days_old=365)
    add_episode(team, "disk full", "new", days_old=1)
    assert [e["content"] for e in episodes.search(team, "disk full")] == ["new", "old"]


def test_old_perfect_match_stays_in_the_top_three(client, team):
    # First in both searches, but 90 days old. The three newer ones match less well.
    add_episode(team, "ERR-5021", "old", days_old=90)
    for n in range(3):
        add_episode(team, "ERR-5021", f"new {n}", embedding=OPPOSITE)
    assert episodes.search(team, "ERR-5021")[0]["content"] == "old"


def test_returns_the_top_three_only(client, team):
    for n in range(5):
        add_episode(team, f"incident {n}")
    assert len(titles(team, "incident")) == 3


def test_message_without_searchable_words_works(client, team):
    add_episode(team, "disk full")
    assert titles(team, "???") == ["disk full"]


def test_score():
    best = episodes.score(2 / 61, age_days=0, importance=1)
    assert best == pytest.approx(1)
    assert episodes.score(2 / 61, age_days=90, importance=1) == pytest.approx(0.99)


def test_teams_do_not_see_each_others_incidents(client, fake_llm, new_team):
    team_a, team_b = new_team(), new_team()
    add_episode(team_a, "ERR-5021 in checkout-api")
    assert titles(team_b, "ERR-5021") == []
    assert say(client, start(client, team_b), "ERR-5021?").json()["memories_used"]["episodes"] == []
    assert "checkout-api" not in fake_llm.instructions[-1]
