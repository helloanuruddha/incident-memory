# Incident Memory

On-call assistant with layered memory. Read PLAN.md before starting a step.

## How we work
- Go step by step. Build only the step I ask for, then stop and wait.
- Never commit or push until I confirm.
- This is also a learning project. Explain changes and decisions in simple words: what, why, and what the alternative was.

## Rules
- Do not add features outside PLAN.md section 1.
- Python 3.15, managed with uv. Add packages with `uv add`, never `pip install`.
- Synchronous psycopg 3, plain SQL. No ORM, LangChain, LangGraph or memory library.
- Only app/llm.py may import the `openai` package.
- Every query on facts, messages or episodes filters by team_id or session_id.
- SQL values are always passed as parameters, never put in with f-strings.
- Tests use a fake LLM and never call a paid API.
- Never open, print or commit .env. Use .env.example for variable names.
- No Docker commands on this machine. CI runs the pgvector container.
- Use only made-up incidents and service names.

## Commands
- Install: uv sync
- Run: uv run uvicorn app.main:app --reload
- Test: uv run pytest -q
- Create tables: uv run python -m scripts.init_db
- Eval: uv run python -m evals.run
