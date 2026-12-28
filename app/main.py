"""FastAPI routes."""

import logging
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import chat
from app.db import pool
from app.llm import LLMError
from app.memory import compact, episodes, facts

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool.open()
    yield
    pool.close()


app = FastAPI(title="Incident Memory", lifespan=lifespan)


class NewSession(BaseModel):
    team_id: str = Field(min_length=1)


class NewMessage(BaseModel):
    message: str = Field(min_length=1)


@app.exception_handler(LLMError)
def llm_failed(request, exc: LLMError):
    logger.error("LLM error: %s", exc)
    return JSONResponse(status_code=502, content={"detail": "The language model is not available. Try again."})


@app.get("/health")
def health():
    with pool.connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}


@app.post("/sessions", status_code=201)
def create_session(body: NewSession):
    return {"session_id": chat.create_session(body.team_id)}


@app.post("/sessions/{session_id}/chat")
def send_message(session_id: UUID, body: NewMessage, background: BackgroundTasks):
    try:
        turn = chat.reply(session_id, body.message)
    except chat.SessionClosed:
        raise HTTPException(status_code=409, detail="This incident is closed. Start a new session.") from None
    if turn is None:
        raise HTTPException(status_code=404, detail="Session not found")
    # These run after the reply is sent, one after the other, so the user does not wait
    background.add_task(facts.update_facts, turn.team_id, turn.message_id)
    background.add_task(compact.compact_if_needed, session_id)
    return {
        "reply": turn.answer,
        "memories_used": {
            "facts": turn.facts_used,
            "summary": turn.summary_used,
            "episodes": turn.episodes_used,
        },
    }


@app.post("/sessions/{session_id}/close")
def close_session(session_id: UUID):
    try:
        episode = episodes.close_session(session_id)
    except episodes.NothingToSave:
        raise HTTPException(status_code=409, detail="This session has no messages to save") from None
    if episode is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return episode


@app.get("/teams/{team_id}/facts")
def list_facts(team_id: str):
    with pool.connection() as conn:
        return facts.current_facts(conn, team_id)


@app.delete("/teams/{team_id}/facts/{fact_id}", status_code=204)
def delete_fact(team_id: str, fact_id: int):
    if not facts.delete_fact(team_id, fact_id):
        raise HTTPException(status_code=404, detail="Fact not found")
