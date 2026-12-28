"""Past incidents: save a report when a session is closed, and find similar ones later."""

from datetime import UTC, datetime
from uuid import UUID

from psycopg import Connection
from psycopg.rows import dict_row
from pydantic import BaseModel

from app import llm
from app.db import pool

TOP_RESULTS = 3

INSTRUCTIONS = """\
You write a short report about an incident that has just been closed, from its chat.
A teammate will read it months later when something similar happens.

Rules:
- Use only what the user said or confirmed. A suggestion from the assistant is not a root cause or a fix.
- If the root cause or the fix is not in the chat, write "Unknown".
- Keep exact error codes, service names, versions and numbers.
- title: one line with the service and the problem.
- symptoms, root_cause, fix: one to three sentences each.
- importance: 0.1 is a small problem, 0.5 affects some users, 1.0 is a full outage or lost data.
"""

# Two searches, by meaning (vec) and by words (kw), joined with Reciprocal Rank Fusion.
# The replace turns AND into OR, so a full question does not need every word to match.
SEARCH_SQL = """
WITH q AS (
    SELECT %(embedding)s::vector AS emb,
           replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS tsq
),
vec AS (
    SELECT e.id, row_number() OVER (ORDER BY e.embedding <=> q.emb) AS rnk
    FROM episodes e, q
    WHERE e.team_id = %(team_id)s
    ORDER BY rnk LIMIT 20
),
kw AS (
    SELECT e.id, row_number() OVER (ORDER BY ts_rank_cd(e.tsv, q.tsq) DESC, e.id) AS rnk
    FROM episodes e, q
    WHERE e.team_id = %(team_id)s AND e.tsv @@ q.tsq
    ORDER BY rnk LIMIT 20
)
SELECT e.id, e.title, e.content, e.importance, e.occurred_at,
       (coalesce(1.0 / (60 + vec.rnk), 0) + coalesce(1.0 / (60 + kw.rnk), 0))::float8 AS rrf
FROM vec
FULL OUTER JOIN kw USING (id)
JOIN episodes e USING (id)
ORDER BY rrf DESC
"""


class IncidentReport(BaseModel):
    title: str
    symptoms: str
    root_cause: str
    fix: str
    importance: float


class NothingToSave(Exception):
    """The session has no messages."""


def close_session(session_id: UUID) -> dict | None:
    """Save the session as an episode. Closing again returns the same one. None if there is no such session."""
    with pool.connection() as conn:
        session = conn.execute("SELECT team_id FROM sessions WHERE id = %s", [session_id]).fetchone()
        if session is None:
            return None
        if saved := _saved_episode(conn, session_id):
            return saved
        # All raw messages, not the summary, so no detail of the fix is lost
        messages = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = %s ORDER BY id", [session_id]
        ).fetchall()
    if not messages:
        raise NothingToSave

    chat = "\n".join(f"{role}: {content}" for role, content in messages)
    report = llm.generate_json(INSTRUCTIONS, [{"role": "user", "content": chat}], IncidentReport)
    content = f"Symptoms: {report.symptoms}\nRoot cause: {report.root_cause}\nFix: {report.fix}"
    embedding = llm.embed(f"{report.title}\n{content}")

    with pool.connection() as conn:
        # session_id is unique, so two requests at the same time still save only one episode
        conn.execute(
            """
            INSERT INTO episodes (team_id, session_id, title, content, importance, embedding)
            VALUES (%s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (session_id) DO NOTHING
            """,
            [session[0], session_id, report.title, content, min(max(report.importance, 0), 1), str(embedding)],
        )
        conn.execute("UPDATE sessions SET closed_at = now() WHERE id = %s AND closed_at IS NULL", [session_id])
        return _saved_episode(conn, session_id)


def _saved_episode(conn: Connection, session_id: UUID) -> dict | None:
    return (
        conn.cursor(row_factory=dict_row)
        .execute(
            "SELECT id, title, content, importance, occurred_at FROM episodes WHERE session_id = %s", [session_id]
        )
        .fetchone()
    )


def search(team_id: str, query: str) -> list[dict]:
    """The team's past incidents that fit the query best, best first."""
    embedding = llm.embed(query)
    with pool.connection() as conn:
        found = (
            conn.cursor(row_factory=dict_row)
            .execute(SEARCH_SQL, {"embedding": str(embedding), "query": query, "team_id": team_id})
            .fetchall()
        )
    now = datetime.now(UTC)
    for episode in found:
        age_days = (now - episode["occurred_at"]).total_seconds() / 86400
        episode["score"] = score(episode.pop("rrf"), age_days, episode["importance"])
    return sorted(found, key=lambda episode: episode["score"], reverse=True)[:TOP_RESULTS]


def score(rrf: float, age_days: float, importance: float) -> float:
    relevance = rrf / (2 / 61)  # scale to 0..1; first place in both searches gives 1
    recency = 0.5 ** (age_days / 90)  # halves every 90 days
    # RRF scores are close together, so recency and importance get small weights and mostly settle near-ties
    return 0.97 * relevance + 0.02 * recency + 0.01 * importance


def as_text(episodes: list[dict]) -> str:
    """For use in a prompt."""
    return "\n\n".join(f"[{e['occurred_at']:%Y-%m-%d}] {e['title']}\n{e['content']}" for e in episodes) or "(none)"
