"""Compare three kinds of memory on the same scenarios and questions.

Full run, writes evals/results.md:  uv run python -m evals.run
Small trial, only prints:           uv run python -m evals.run --runs 1 --only update-01 long-01
"""

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.rows import dict_row

from app import chat, llm
from app.config import CHAT_MODEL, EMBED_MODEL
from app.db import pool
from app.memory import compact, episodes, facts

FOLDER = Path(__file__).parent
MODES = ("none", "vector_only", "layered")
TYPES = {"recall": "Recall", "update": "Update", "incident": "Past incident", "long_chat": "Long chat"}
PAST_MESSAGES = 5  # what vector_only gets
WORKERS = 8  # scenarios at the same time; most of the time they wait for the LLM
DAYS_BETWEEN_SESSIONS = 30


def load_scenarios() -> list[dict]:
    return json.loads((FOLDER / "scenarios.json").read_text(encoding="utf-8"))


def filler(count: int) -> list[str]:
    """Long, unimportant messages that push the early ones out of the chat window."""
    lines = "\n".join(f"pod-{pod} GET /status 200 in {30 + pod} ms, memory normal, no errors in the log" for pod in range(9))
    return [f"Check {n}: nothing new, everything looks normal here.\n{lines}" for n in range(1, count + 1)]


def save_message(team: str, session: UUID, text: str, when: datetime, mode: str) -> int:
    """Save a scripted user message with a fixed answer, so every mode gets exactly the same history."""
    embedding = str(llm.embed(text)) if mode == "vector_only" else None
    with pool.connection() as conn:
        message_id = conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content, embedding, created_at)
            VALUES (%s, %s, 'user', %s, %s::vector, %s) RETURNING id
            """,
            [session, team, text, embedding, when],
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO messages (session_id, team_id, role, content, created_at)
            VALUES (%s, %s, 'assistant', 'Noted.', %s)
            """,
            [session, team, when],
        )
    return message_id


def play_sessions(team: str, scenario: dict, mode: str) -> UUID:
    """Save the scripted sessions, and return the session in which the question is asked."""
    sessions = scenario["sessions"]
    start = datetime.now(UTC) - timedelta(days=DAYS_BETWEEN_SESSIONS * len(sessions))
    for number, messages in enumerate(sessions):
        session = chat.create_session(team)
        session_start = start + timedelta(days=DAYS_BETWEEN_SESSIONS * number)
        for minute, text in enumerate([*messages, *filler(scenario.get("filler_messages", 0))]):
            message_id = save_message(team, session, text, session_start + timedelta(minutes=minute), mode)
            if mode == "layered":  # the same two steps that main.py runs in the background
                facts.update_facts(team, message_id)
                compact.compact_if_needed(session)
        if mode == "layered" and scenario["type"] == "incident":
            episode = episodes.close_session(session)
            with pool.connection() as conn:
                conn.execute(
                    "UPDATE episodes SET occurred_at = %s WHERE id = %s AND team_id = %s",
                    [session_start, episode["id"], team],
                )
    # A long chat is asked about in the same session, everything else in a new one
    return session if scenario["type"] == "long_chat" else chat.create_session(team)


def similar_messages(team: str, session: UUID, question: str) -> str:
    """The team's most similar messages from other sessions, each with its date."""
    with pool.connection() as conn:
        found = conn.execute(
            """
            SELECT created_at, content FROM messages
            WHERE team_id = %s AND session_id <> %s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector LIMIT %s
            """,
            [team, session, str(llm.embed(question)), PAST_MESSAGES],
        ).fetchall()
    return "\n".join(f"[{when:%Y-%m-%d}] {content}" for when, content in found) or "(none)"


def ask(team: str, session: UUID, question: str, mode: str) -> str:
    if mode == "layered":
        return chat.reply(session, question).answer
    instructions = chat.build_instructions("", [], [])
    if mode == "vector_only":
        instructions += (
            "\n\nPAST MESSAGES of this team, found by a search. If they disagree, trust the newest one:\n"
            + similar_messages(team, session, question)
        )
    with pool.connection() as conn:
        history = (
            conn.cursor(row_factory=dict_row)
            .execute("SELECT role, content FROM messages WHERE session_id = %s ORDER BY id", [session])
            .fetchall()
        )
    return llm.generate(instructions, [*history, {"role": "user", "content": question}])


def contains(answer: str, text: str) -> bool:
    """Ignores upper and lower case. "40" is not found inside "140"."""
    start = r"(?<!\w)" if text[0].isalnum() else ""
    return re.search(start + re.escape(text) + (r"(?!\d)" if text[-1].isdigit() else ""), answer, re.I) is not None


def run_one(scenario: dict, mode: str, run: int) -> dict:
    """Play one scenario in one mode with a fresh team, then remove the team's data."""
    team = f"eval-{uuid4()}"
    try:
        session = play_sessions(team, scenario, mode)
        answer = ask(team, session, scenario["question"], mode)
        prompt_tokens = llm.prompt_tokens.get()
    finally:
        with pool.connection() as conn:
            for table in ("facts", "episodes", "sessions"):  # messages go together with their session
                conn.execute(f"DELETE FROM {table} WHERE team_id = %s", [team])
    has_old_value = any(contains(answer, text) for text in scenario["must_not_contain"])
    return {
        "scenario": scenario["id"],
        "type": scenario["type"],
        "mode": mode,
        "run": run,
        "answer": answer,
        "correct": all(contains(answer, text) for text in scenario["must_contain"]) and not has_old_value,
        "stale": has_old_value,
        "prompt_tokens": prompt_tokens,
    }


def percent(results: list[dict], key: str) -> str:
    if not results:
        return "-"
    return f"{100 * sum(r[key] for r in results) / len(results):.0f}%"


def as_markdown(results: list[dict], runs: int) -> str:
    by_mode = defaultdict(list)
    for result in results:
        by_mode[result["mode"]].append(result)
    lines = [
        "# Evaluation results",
        "",
        f"{datetime.now(UTC):%Y-%m-%d}, chat model `{CHAT_MODEL}`, embedding model `{EMBED_MODEL}`, "
        f"{len({r['scenario'] for r in results})} scenarios, average of {runs} run(s).",
        "",
        "| Mode | Correct answers | Stale answers (update scenarios) | Prompt tokens per question |",
        "|---|---|---|---|",
    ]
    for mode in MODES:
        rows = by_mode[mode]
        updates = [r for r in rows if r["type"] == "update"]
        tokens = sum(r["prompt_tokens"] for r in rows) / len(rows)
        lines.append(f"| `{mode}` | {percent(rows, 'correct')} | {percent(updates, 'stale')} | {tokens:.0f} |")
    lines += ["", "Correct answers by type:", "", f"| Mode | {' | '.join(TYPES.values())} |", "|---" * 5 + "|"]
    for mode in MODES:
        cells = [percent([r for r in by_mode[mode] if r["type"] == kind], "correct") for kind in TYPES]
        lines.append(f"| `{mode}` | {' | '.join(cells)} |")
    lines += [
        "",
        "Prompt tokens count only the call that answers the question. In `layered`, the fact writer, "
        "compaction and incident reports also use tokens, and those are not in the table.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", nargs="+", metavar="ID", help="a few scenarios, only printed")
    args = parser.parse_args()
    scenarios = [s for s in load_scenarios() if not args.only or s["id"] in args.only]
    if args.runs < 1 or not scenarios:
        parser.error("nothing to run")

    jobs = [(s, mode, run) for run in range(1, args.runs + 1) for s in scenarios for mode in MODES]
    jobs.sort(key=lambda job: job[0]["type"] != "long_chat")  # the slowest first, so the run ends sooner
    pool.open()
    results = []
    try:
        with ThreadPoolExecutor(WORKERS) as threads:
            for result in threads.map(lambda job: run_one(*job), jobs):
                results.append(result)
                mark = "ok   " if result["correct"] else "WRONG"
                answer = result["answer"].replace("\n", " ")[:80]
                print(f"{mark} {result['scenario']:12} {result['mode']:12} {answer}", flush=True)
    finally:
        pool.close()

    table = as_markdown(results, args.runs)
    print("\n" + table)
    if not args.only:
        (FOLDER / "results.md").write_text(table, encoding="utf-8")
        (FOLDER / "answers.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
