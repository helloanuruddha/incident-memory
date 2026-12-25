"""Fact writer: learns lasting facts about a team's services from what users say."""

import logging
from typing import Literal

from psycopg import Connection
from psycopg.rows import dict_row
from pydantic import BaseModel

from app import llm
from app.db import pool

logger = logging.getLogger(__name__)

CONTEXT_MESSAGES = 6

INSTRUCTIONS = """\
You maintain a list of lasting facts about a team's services.
You get the current facts, some recent messages, and one new user message.
Return the changes that the NEW USER MESSAGE makes to the facts.

Actions:
- add: a fact that is not in the list yet
- update: a fact in the list now has a different value
- delete: the user says a fact is no longer true and gives no new value, or asks to forget it
- ignore: nothing to change. An empty list means the same, and is the usual result

Rules:
- Use only what the user states as true now. The recent messages are only there to explain \
words like "it" or "yes". Never take a fact from an assistant message.
- Questions, guesses, and plans that have not happened yet are not facts.
- Skip temporary things such as errors, outages and what someone is trying during an incident.
- subject is the service name, for example payments-api.
- Reuse the subject and attribute names already in the list.
- Preferred attributes: runtime, region, database, owner, depends_on, alert_channel. \
Use another short name only if none of these fit.
- value is short, for example GKE. For delete, value is null.
- For a list such as depends_on, value is the full new list, separated by commas.
"""


class FactChange(BaseModel):
    action: Literal["add", "update", "delete", "ignore"]
    subject: str
    attribute: str
    value: str | None


class FactChanges(BaseModel):
    # OpenAI needs an object at the top level, so the list sits inside one
    changes: list[FactChange]


def current_facts(conn: Connection, team_id: str) -> list[dict]:
    return (
        conn.cursor(row_factory=dict_row)
        .execute(
            """
            SELECT id, subject, attribute, value, valid_from FROM facts
            WHERE team_id = %s AND valid_to IS NULL
            ORDER BY subject, attribute
            """,
            [team_id],
        )
        .fetchall()
    )


def as_text(facts: list[dict]) -> str:
    """One fact per line, for use in a prompt."""
    return "\n".join(f"- {f['subject']} | {f['attribute']} | {f['value']}" for f in facts) or "(none)"


def delete_fact(team_id: str, fact_id: int) -> bool:
    """Permanently delete a fact and its older versions. Returns False if this team has no such fact."""
    with pool.connection() as conn:
        result = conn.execute(
            """
            DELETE FROM facts f USING facts chosen
            WHERE chosen.id = %(id)s AND chosen.team_id = %(team)s AND f.team_id = %(team)s
              AND f.subject = chosen.subject AND f.attribute = chosen.attribute
            """,
            {"id": fact_id, "team": team_id},
        )
    return result.rowcount > 0


def update_facts(team_id: str, message_id: int) -> None:
    """Runs in the background after a reply. A problem here is logged and never reaches the chat."""
    try:
        changes = _find_changes(team_id, message_id)
        _apply(team_id, message_id, changes)
    except Exception:
        logger.exception("Fact writer skipped message %s", message_id)


def _find_changes(team_id: str, message_id: int) -> list[FactChange]:
    """Ask the LLM what this user message changes."""
    with pool.connection() as conn:
        facts = current_facts(conn, team_id)
        session_id, new_message = conn.execute(
            "SELECT session_id, content FROM messages WHERE id = %s AND team_id = %s", [message_id, team_id]
        ).fetchone()
        recent = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = %s AND id < %s ORDER BY id DESC LIMIT %s",
            [session_id, message_id, CONTEXT_MESSAGES],
        ).fetchall()

    context = "\n".join(f"{role}: {content}" for role, content in reversed(recent)) or "(none)"
    prompt = (
        f"CURRENT FACTS (subject | attribute | value):\n{as_text(facts)}\n\n"
        f"RECENT MESSAGES:\n{context}\n\n"
        f"NEW USER MESSAGE:\n{new_message}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        return llm.generate_json(INSTRUCTIONS, messages, FactChanges).changes
    except llm.LLMError as exc:
        logger.warning("Fact writer is trying again: %s", exc)
        return llm.generate_json(INSTRUCTIONS, messages, FactChanges).changes


def _apply(team_id: str, message_id: int, changes: list[FactChange]) -> None:
    """Save the changes in one transaction: all of them, or none."""
    with pool.connection() as conn:
        # One writer per team at a time. The lock is released when the transaction ends.
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [team_id])
        for change in changes:
            subject = change.subject.strip().lower()
            attribute = change.attribute.strip().lower().replace(" ", "_")
            value = (change.value or "").strip()
            if change.action == "ignore" or not subject or not attribute:
                continue
            if change.action != "delete" and not value:
                continue

            current = conn.execute(
                """
                SELECT id, value, source_message_id FROM facts
                WHERE team_id = %s AND subject = %s AND attribute = %s AND valid_to IS NULL
                """,
                [team_id, subject, attribute],
            ).fetchone()
            if current:
                fact_id, old_value, source_id = current
                if source_id and source_id > message_id:
                    continue  # a newer message already set this fact
                if change.action != "delete" and value == old_value:
                    continue  # nothing new
                # End the old value but keep the row as history
                conn.execute(
                    "UPDATE facts SET valid_to = clock_timestamp() WHERE id = %s AND team_id = %s",
                    [fact_id, team_id],
                )
            # "add" and "update" do the same thing, so a wrong label from the LLM does no harm
            if change.action != "delete":
                conn.execute(
                    """
                    INSERT INTO facts (team_id, subject, attribute, value, source_message_id, valid_from)
                    VALUES (%s, %s, %s, %s, %s, clock_timestamp())
                    """,
                    [team_id, subject, attribute, value, message_id],
                )
