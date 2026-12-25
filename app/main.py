"""FastAPI routes."""

import logging
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import chat
from app.db import pool
from app.llm import LLMError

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
def send_message(session_id: UUID, body: NewMessage):
    answer = chat.reply(session_id, body.message)
    if answer is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"reply": answer}
