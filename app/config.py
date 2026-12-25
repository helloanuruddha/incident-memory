"""Settings from the environment. Locally they come from .env."""

import os

from dotenv import load_dotenv

# Does not replace variables that are already set, so tests and CI can use their own.
load_dotenv()


def required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. See .env.example.")
    return value


DATABASE_URL = required("DATABASE_URL")

# Checked in llm.py when first used, so tests and CI can run without a key.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
CHAT_MODEL = os.environ.get("CHAT_MODEL") or "gpt-6-luna"
EMBED_MODEL = os.environ.get("EMBED_MODEL") or "text-embedding-3-small"
EMBED_DIM = int(os.environ.get("EMBED_DIM") or 768)
