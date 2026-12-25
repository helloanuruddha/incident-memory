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
