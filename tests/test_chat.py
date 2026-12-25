from uuid import uuid4


def start(client, team):
    response = client.post("/sessions", json={"team_id": team})
    assert response.status_code == 201
    return response.json()["session_id"]


def say(client, session_id, message):
    return client.post(f"/sessions/{session_id}/chat", json={"message": message})


def test_same_session_sends_earlier_messages(client, fake_llm, team):
    session = start(client, team)
    assert say(client, session, "payments-api is down").json()["reply"] == "fake reply 1"
    say(client, session, "what did I just say?")
    assert fake_llm.calls[-1] == [
        {"role": "user", "content": "payments-api is down"},
        {"role": "assistant", "content": "fake reply 1"},
        {"role": "user", "content": "what did I just say?"},
    ]


def test_new_session_starts_empty(client, fake_llm, team):
    say(client, start(client, team), "payments-api is down")
    say(client, start(client, team), "what did I just say?")
    assert fake_llm.calls[-1] == [{"role": "user", "content": "what did I just say?"}]


def test_failed_llm_call_saves_nothing(client, fake_llm, team):
    session = start(client, team)
    fake_llm.fail = True
    assert say(client, session, "lost message").status_code == 502
    fake_llm.fail = False
    say(client, session, "second try")
    assert fake_llm.calls[-1] == [{"role": "user", "content": "second try"}]


def test_unknown_session_is_404(client):
    assert say(client, uuid4(), "hello").status_code == 404


def test_empty_message_is_rejected(client, team):
    assert say(client, start(client, team), "").status_code == 422
