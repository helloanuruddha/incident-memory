import pytest

from app.db import pool
from app.memory import compact


@pytest.fixture(autouse=True)
def low_limit(monkeypatch):
    monkeypatch.setattr(compact, "TOKEN_LIMIT", 100)


def add_messages(session, team, first, last, words=10):
    """Save messages numbered first..last, taking turns between user and assistant. Returns their ids."""
    with pool.connection() as conn:
        rows = conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content)
            SELECT %s, %s, CASE WHEN n %% 2 = 1 THEN 'user' ELSE 'assistant' END,
                   'message-' || n || '.' || repeat(' word', %s)
            FROM generate_series(%s::int, %s::int) AS n ORDER BY n
            RETURNING id
            """,
            [session, team, words, first, last],
        ).fetchall()
    return [row[0] for row in rows]


def load(session):
    with pool.connection() as conn:
        return conn.execute("SELECT summary, summarized_upto FROM sessions WHERE id = %s", [session]).fetchone()


@pytest.fixture
def session(client, team):
    return client.post("/sessions", json={"team_id": team}).json()["session_id"]


def test_long_chat_is_summarized_and_used_in_the_next_prompt(client, fake_llm, team, session):
    ids = add_messages(session, team, 1, 30)
    compact.compact_if_needed(session)

    summary, upto = load(session)
    headings = [line for line in summary.splitlines() if not line.startswith("-")]
    assert headings == ["Problem:", "Tried so far:", "Findings:", "Decisions:", "Open questions:"]
    assert upto == ids[19]
    assert "message-20." in fake_llm.summary_prompts[0]
    assert "message-21." not in fake_llm.summary_prompts[0]

    body = client.post(f"/sessions/{session}/chat", json={"message": "what now?"}).json()
    sent = [m["content"].split(".")[0] for m in fake_llm.calls[-1]]
    assert sent == [f"message-{n}" for n in range(21, 31)] + ["what now?"]
    assert "checkout is down" in fake_llm.instructions[-1]
    assert body["memories_used"]["summary"] == summary

    # The raw messages are never deleted: 30 + the new question and its reply
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM messages WHERE session_id = %s", [session]).fetchone() == (32,)


def test_chat_endpoint_starts_compaction(client, fake_llm, team, session):
    add_messages(session, team, 1, 20)
    client.post(f"/sessions/{session}/chat", json={"message": "still down"})
    assert load(session)[0] != ""


def test_next_compaction_builds_on_the_old_summary(client, fake_llm, team, session):
    ids = add_messages(session, team, 1, 20)
    compact.compact_if_needed(session)
    add_messages(session, team, 21, 30)
    compact.compact_if_needed(session)

    prompt = fake_llm.summary_prompts[1]
    assert "checkout is down" in prompt  # the old summary
    assert "message-10." not in prompt  # already summarized
    assert "message-11." in prompt and "message-20." in prompt
    assert load(session)[1] == ids[-1]


def test_short_chat_is_left_alone(client, fake_llm, team, session):
    add_messages(session, team, 1, 12, words=1)
    compact.compact_if_needed(session)
    assert fake_llm.summary_prompts == []
    assert load(session) == ("", 0)


def test_last_ten_messages_are_never_summarized(client, fake_llm, team, session):
    add_messages(session, team, 1, 10, words=200)
    compact.compact_if_needed(session)
    assert fake_llm.summary_prompts == []


def test_does_not_overwrite_another_compaction(client, fake_llm, team, session, monkeypatch):
    add_messages(session, team, 1, 20)

    def slow_llm(instructions, messages, schema):
        # While we wait for the LLM, another request finishes its own compaction
        with pool.connection() as conn:
            conn.execute("UPDATE sessions SET summary = 'other', summarized_upto = 5 WHERE id = %s", [session])
        return schema.model_validate(fake_llm.summary_reply)

    monkeypatch.setattr(compact.llm, "generate_json", slow_llm)
    compact.compact_if_needed(session)
    assert load(session) == ("other", 5)


def test_failed_compaction_changes_nothing(client, fake_llm, team, session):
    add_messages(session, team, 1, 20)
    fake_llm.fail = True
    compact.compact_if_needed(session)
    assert load(session) == ("", 0)
