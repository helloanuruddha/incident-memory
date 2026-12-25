"""Stands in for app/llm.py in tests: free, instant and always the same."""

from app.config import EMBED_DIM
from app.llm import LLMError


class FakeLLM:
    def __init__(self):
        self.calls = []  # the messages sent in each generate() call
        self.json_reply = None  # what generate_json() returns
        self.fail = False  # set to True to act like OpenAI is down

    def generate(self, instructions, messages):
        if self.fail:
            raise LLMError("fake failure")
        self.calls.append(messages)
        return f"fake reply {len(self.calls)}"

    def generate_json(self, instructions, messages, schema):
        if self.fail:
            raise LLMError("fake failure")
        return schema.model_validate(self.json_reply)

    def embed(self, text):
        return [0.1] * EMBED_DIM
