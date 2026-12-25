"""Stands in for app/llm.py in tests: free, instant and always the same."""

from app.config import EMBED_DIM
from app.llm import LLMError


class FakeLLM:
    def __init__(self):
        self.calls = []  # the messages sent in each generate() call
        self.instructions = []  # the instructions sent in each generate() call
        self.json_reply = {"changes": []}  # what the fact writer gets
        self.summary_reply = {  # what compaction gets
            "problem": ["checkout is down"], "tried_so_far": [], "findings": [], "decisions": [], "open_questions": []
        }
        self.summary_prompts = []  # what compaction sent
        self.json_failures = 0  # how many times generate_json() fails first
        self.fail = False  # set to True to act like OpenAI is down

    def generate(self, instructions, messages):
        if self.fail:
            raise LLMError("fake failure")
        self.calls.append(messages)
        self.instructions.append(instructions)
        return f"fake reply {len(self.calls)}"

    def generate_json(self, instructions, messages, schema):
        if self.fail or self.json_failures > 0:
            self.json_failures -= 1
            raise LLMError("fake failure")
        if schema.__name__ == "Summary":
            self.summary_prompts.append(messages[0]["content"])
            return schema.model_validate(self.summary_reply)
        return schema.model_validate(self.json_reply)

    def embed(self, text):
        return [0.1] * EMBED_DIM
