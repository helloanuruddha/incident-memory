"""The only file that talks to the LLM provider (OpenAI)."""

from contextvars import ContextVar
from functools import cache

import openai
from pydantic import BaseModel, ValidationError

from app.config import CHAT_MODEL, EMBED_DIM, EMBED_MODEL, OPENAI_API_KEY

# Sent with every chat model call.
CHAT_OPTIONS = {
    "model": CHAT_MODEL,
    "reasoning": {"effort": "low"},  # quick answers
    "store": False,  # our database is the memory, so OpenAI does not need to keep a copy
}

# Size of the last generate() prompt. The evaluation reads it. Each thread has its own value.
prompt_tokens: ContextVar[int] = ContextVar("prompt_tokens", default=0)


class LLMError(Exception):
    """The LLM call failed or gave no usable answer."""


@cache
def _client() -> openai.OpenAI:
    if not OPENAI_API_KEY:
        raise LLMError("OPENAI_API_KEY is not set. See .env.example.")
    return openai.OpenAI(api_key=OPENAI_API_KEY, timeout=60)


def generate(instructions: str, messages: list[dict]) -> str:
    """Return a text reply. Each message is {"role": "user" or "assistant", "content": "..."}."""
    try:
        response = _client().responses.create(instructions=instructions, input=messages, **CHAT_OPTIONS)
    except openai.OpenAIError as exc:
        raise LLMError(f"Chat call failed: {type(exc).__name__}") from exc
    if response.status != "completed" or not response.output_text:
        raise LLMError(f"No usable reply, status: {response.status}")
    prompt_tokens.set(response.usage.input_tokens if response.usage else 0)
    return response.output_text


def generate_json[T: BaseModel](instructions: str, messages: list[dict], schema: type[T]) -> T:
    """Return a reply in the shape of the given Pydantic model."""
    try:
        response = _client().responses.parse(
            instructions=instructions, input=messages, text_format=schema, **CHAT_OPTIONS
        )
    except (openai.OpenAIError, ValidationError) as exc:
        raise LLMError(f"JSON call failed: {type(exc).__name__}") from exc
    if response.status != "completed" or response.output_parsed is None:
        raise LLMError(f"No usable JSON, status: {response.status}")
    return response.output_parsed


def embed(text: str) -> list[float]:
    """Turn text into a list of EMBED_DIM numbers, used to search by meaning."""
    try:
        response = _client().embeddings.create(model=EMBED_MODEL, input=text, dimensions=EMBED_DIM)
    except openai.OpenAIError as exc:
        raise LLMError(f"Embedding call failed: {type(exc).__name__}") from exc
    return response.data[0].embedding
