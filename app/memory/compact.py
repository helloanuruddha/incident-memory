"""Compaction: turns the older part of a long session into a short summary."""

import logging
from uuid import UUID

from pydantic import BaseModel

from app import llm
from app.db import pool

logger = logging.getLogger(__name__)

TOKEN_LIMIT = 3000  # compact when the unsummarized messages are larger than this
KEEP_MESSAGES = 10  # the newest messages always stay word for word

INSTRUCTIONS = """\
You keep the running summary of an on-call incident chat.
You get the current summary and the messages that are about to leave the chat window.
Return one updated summary that covers both.

Rules:
- Keep exact details: error codes, times, versions, numbers, and names of services and people.
- Carry over everything from the current summary that still matters. \
If a newer message corrects it, keep only the corrected version.
- Put something under tried_so_far, findings or decisions only if the user said it or agreed to it. \
A suggestion from the assistant is not a finding.
- Move answered questions out of open_questions.
- Write short points, under 300 words in total. Use an empty list when there is nothing to say.
"""


class Summary(BaseModel):
    problem: list[str]
    tried_so_far: list[str]
    findings: list[str]
    decisions: list[str]
    open_questions: list[str]

    def as_text(self) -> str:
        """The code writes the headings, so they are always the same."""
        sections = {
            "Problem": self.problem,
            "Tried so far": self.tried_so_far,
            "Findings": self.findings,
            "Decisions": self.decisions,
            "Open questions": self.open_questions,
        }
        return "\n".join(
            f"{heading}:\n" + ("\n".join(f"- {point}" for point in points) or "- (none)")
            for heading, points in sections.items()
        )


def estimate_tokens(text: str) -> int:
    """Rough but free: one token is about 4 characters of English."""
    return len(text) // 4


def compact_if_needed(session_id: UUID) -> None:
    """Runs in the background after the fact writer. If it fails, the next message tries again."""
    try:
        _compact(session_id)
    except Exception:
        logger.exception("Compaction skipped for session %s", session_id)


def _compact(session_id: UUID) -> None:
    with pool.connection() as conn:
        old_summary, old_upto = conn.execute(
            "SELECT summary, summarized_upto FROM sessions WHERE id = %s", [session_id]
        ).fetchone()
        messages = conn.execute(
            "SELECT id, role, content FROM messages WHERE session_id = %s AND id > %s ORDER BY id",
            [session_id, old_upto],
        ).fetchall()

    leaving = messages[:-KEEP_MESSAGES]
    size = sum(estimate_tokens(content) for _, _, content in messages)
    if size <= TOKEN_LIMIT or not leaving:
        return

    chat = "\n".join(f"{role}: {content}" for _, role, content in leaving)
    prompt = f"CURRENT SUMMARY:\n{old_summary or '(none)'}\n\nMESSAGES LEAVING THE CHAT WINDOW:\n{chat}"
    summary = llm.generate_json(INSTRUCTIONS, [{"role": "user", "content": prompt}], Summary)

    # One statement, so the summary and its position always change together.
    # If another request compacted in the meantime, summarized_upto is different and nothing is saved.
    with pool.connection() as conn:
        conn.execute(
            """
            UPDATE sessions SET summary = %(summary)s, summarized_upto = %(new_upto)s
            WHERE id = %(id)s AND summarized_upto = %(old_upto)s
            """,
            {"summary": summary.as_text(), "new_upto": leaving[-1][0], "id": session_id, "old_upto": old_upto},
        )
