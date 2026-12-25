"""Read path: load memory, build the prompt, reply."""

from dataclasses import dataclass
from uuid import UUID

from psycopg.rows import dict_row

from app import llm
from app.db import pool
from app.memory import facts

INSTRUCTIONS = """\
You are an on-call assistant. You help engineers investigate and fix incidents.
Keep answers short and practical.
Use what the user told you in this conversation. If you do not know something \
about their services or past incidents, say so. Never make it up.

You may get a summary of the earlier part of this conversation, and known facts about the \
team's services as subject | attribute | value. If the summary and a fact disagree, trust the \
fact. If the user's recent messages correct either one, trust the user.
"""


@dataclass
class Turn:
    """One finished question and answer."""

    answer: str
    team_id: str
    message_id: int  # the saved user message
    facts_used: list[dict]
    summary_used: str


def build_instructions(summary: str, team_facts: list[dict]) -> str:
    return (
        f"{INSTRUCTIONS}\n"
        f"KNOWN FACTS:\n{facts.as_text(team_facts)}\n\n"
        f"SUMMARY OF EARLIER MESSAGES:\n{summary or '(none)'}"
    )


def create_session(team_id: str) -> UUID:
    with pool.connection() as conn:
        row = conn.execute("INSERT INTO sessions (team_id) VALUES (%s) RETURNING id", [team_id]).fetchone()
    return row[0]


def reply(session_id: UUID, text: str) -> Turn | None:
    """Answer a message and save both sides. Returns None if the session does not exist."""
    with pool.connection() as conn:
        session = conn.execute(
            "SELECT team_id, summary, summarized_upto FROM sessions WHERE id = %s", [session_id]
        ).fetchone()
        if session is None:
            return None
        team_id, summary, summarized_upto = session
        # Working memory: this session's messages that are not in the summary yet
        history = (
            conn.cursor(row_factory=dict_row)
            .execute(
                "SELECT role, content FROM messages WHERE session_id = %s AND id > %s ORDER BY id",
                [session_id, summarized_upto],
            )
            .fetchall()
        )
        # What any session of this team has learned
        team_facts = facts.current_facts(conn, team_id)

    # The LLM call is slow, so no database connection is held while waiting.
    instructions = build_instructions(summary, team_facts)
    answer = llm.generate(instructions, [*history, {"role": "user", "content": text}])

    # Saved together after the reply, so a failed call never leaves half a turn behind.
    with pool.connection() as conn:
        (message_id,) = conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content)
            VALUES (%(session)s, %(team)s, 'user', %(text)s)
            RETURNING id
            """,
            {"session": session_id, "team": team_id, "text": text},
        ).fetchone()
        conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content)
            VALUES (%(session)s, %(team)s, 'assistant', %(answer)s)
            """,
            {"session": session_id, "team": team_id, "answer": answer},
        )
    return Turn(answer, team_id, message_id, team_facts, summary)
