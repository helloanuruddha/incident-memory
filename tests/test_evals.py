from collections import Counter
from uuid import uuid4

import pytest

from app.db import pool
from evals import run

SCENARIOS = {s["id"]: s for s in run.load_scenarios()}


def test_scenarios_follow_the_plan():
    assert len(SCENARIOS) == 18
    assert Counter(s["type"] for s in SCENARIOS.values()) == {"update": 9, "recall": 3, "incident": 3, "long_chat": 3}
    for scenario in SCENARIOS.values():
        script = " ".join(text for session in scenario["sessions"] for text in session)
        for text in scenario["must_contain"]:
            assert run.contains(script, text)  # the answer was really said
            assert not run.contains(scenario["question"], text)  # and the question does not give it away
        assert bool(scenario["must_not_contain"]) == (scenario["type"] == "update")


def test_contains():
    assert run.contains("It runs on gke.", "GKE")
    assert run.contains("PostgreSQL", "Postgres")
    assert not run.contains("140", "40")
    assert not run.contains("400", "40")


def test_old_value_makes_an_answer_stale_and_wrong(client, fake_llm, monkeypatch):
    monkeypatch.setattr(run, "ask", lambda *_: "GKE, before that Cloud Run")
    result = run.run_one(SCENARIOS["update-01"], "none", 1)
    assert result["stale"] and not result["correct"]


@pytest.mark.parametrize(
    ("mode", "sees_past"), [("none", False), ("vector_only", True), ("layered", False)]
)
def test_each_mode_gets_its_own_memory(client, fake_llm, mode, sees_past):
    # The fake fact writer finds nothing, so layered must not see the raw old messages either
    run.run_one(SCENARIOS["update-01"], mode, 1)
    assert ("We moved payments-api to GKE" in fake_llm.instructions[-1]) == sees_past
    assert len(fake_llm.calls[-1]) == 1  # a new session, so only the question


def test_layered_uses_incident_reports(client, fake_llm):
    run.run_one(SCENARIOS["incident-01"], "layered", 1)
    assert len(fake_llm.report_prompts) == 4
    assert "Fix: Raised the limit." in fake_llm.instructions[-1]


def test_long_chat_is_compacted_before_the_question(client, fake_llm):
    run.run_one(SCENARIOS["long-01"], "layered", 1)
    assert "SUP-8841" in fake_llm.summary_prompts[0]  # the detail has left the chat window
    assert "SUP-8841" not in str(fake_llm.calls[-1])


def test_data_is_removed_afterwards(client, fake_llm, monkeypatch):
    name = uuid4()
    monkeypatch.setattr(run, "uuid4", lambda: name)
    run.run_one(SCENARIOS["update-01"], "layered", 1)
    with pool.connection() as conn:
        for table in ("sessions", "messages", "facts", "episodes"):
            left = conn.execute(f"SELECT count(*) FROM {table} WHERE team_id = %s", [f"eval-{name}"]).fetchone()[0]
            assert left == 0


def test_table_has_a_row_for_each_mode():
    row = {"scenario": "x", "type": "update", "correct": True, "stale": False, "prompt_tokens": 100}
    results = [{**row, "mode": mode} for mode in run.MODES]
    results[0] |= {"correct": False, "stale": True}
    table = run.as_markdown(results, 1)
    assert "| `none` | 0% | 100% | 100 |" in table
    assert "| `layered` | 100% | 0% | 100 |" in table
