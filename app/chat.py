"""Read path: load memory, build the prompt, reply."""

from uuid import UUID

from psycopg.rows import dict_row

from app import llm
from app.db import pool

INSTRUCTIONS = """\
You are an on-call assistant. You help engineers investigate and fix incidents.
Keep answers short and practical.
Use what the user told you in this conversation. If you do not know something \
about their services or past incidents, say so. Never make it up.
"""


def create_session(team_id: str) -> UUID:
    with pool.connection() as conn:
        row = conn.execute("INSERT INTO sessions (team_id) VALUES (%s) RETURNING id", [team_id]).fetchone()
    return row[0]


def reply(session_id: UUID, text: str) -> str | None:
    """Answer a message and save both sides. Returns None if the session does not exist."""
    with pool.connection() as conn:
        session = conn.execute(
            "SELECT team_id, summarized_upto FROM sessions WHERE id = %s", [session_id]
        ).fetchone()
        if session is None:
            return None
        team_id, summarized_upto = session
        # Working memory: this session's messages that are not in the summary yet
        history = (
            conn.cursor(row_factory=dict_row)
            .execute(
                "SELECT role, content FROM messages WHERE session_id = %s AND id > %s ORDER BY id",
                [session_id, summarized_upto],
            )
            .fetchall()
        )

    # The LLM call is slow, so no database connection is held while waiting.
    answer = llm.generate(INSTRUCTIONS, [*history, {"role": "user", "content": text}])

    # Saved together after the reply, so a failed call never leaves half a turn behind.
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content)
            VALUES (%(session)s, %(team)s, 'user', %(text)s)
            """,
            {"session": session_id, "team": team_id, "text": text},
        )
        conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content)
            VALUES (%(session)s, %(team)s, 'assistant', %(answer)s)
            """,
            {"session": session_id, "team": team_id, "answer": answer},
        )
    return answer
