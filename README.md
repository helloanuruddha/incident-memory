# Incident Memory

[![CI](https://github.com/helloanuruddha/incident-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/helloanuruddha/incident-memory/actions/workflows/ci.yml)

An on-call assistant that remembers a team's services, past incidents and fixes across chat sessions, using four layers of memory instead of one vector search.

## Results

Three kinds of memory answered the same 18 scripted scenarios with the same chat model (`gpt-6-luna`). Average of 3 runs:

| Mode | What it gets | Correct answers | Stale answers | Prompt tokens per question |
|---|---|---|---|---|
| `none` | Current session only | 17% | 0% | 1098 |
| `vector_only` | Current session + the 5 most similar past messages, with dates | 91% | 11% | 1188 |
| `layered` | This project | **100%** | **0%** | 660 |

A stale answer gives an old value after it has changed. It is measured on the 9 update scenarios.

Read these numbers with care:

- **The stale answers come from one scenario.** In `update-08`, many old messages mention Redis and one new message says "It is DynamoDB now" without naming the service. `vector_only` answered "Redis" in all 3 runs. In the other 8 update scenarios it was never stale.
- **Past incidents were a tie.** `vector_only` and `layered` both got 100%.
- **The token saving comes from long chats**, where the summary replaces old messages. In the short scenarios, `layered` and `vector_only` prompts are small and close in size.
- **Writing memory costs extra tokens.** The fact writer, compaction and incident reports call the model too, and the table does not count them.

Correct answers by type are in [evals/results.md](evals/results.md), and every single answer is in [evals/answers.json](evals/answers.json).

## How it works

```mermaid
flowchart LR
    U[New message] --> R[Load facts, summary,<br/>recent turns, similar incidents]
    R --> P[Build prompt]
    P --> L[LLM]
    L --> A[Reply]
    A -. background .-> W[Fact writer]
    W --> C{Over budget?}
    C -- yes --> S[Compact into summary]
    W --> DB[(Postgres + pgvector)]
    S --> DB
    DB --> R
```

| Layer | Holds | Shared with |
|---|---|---|
| Working | Recent messages, word for word | This session |
| Summary | Running summary of the older messages | This session |
| Facts | Current values, such as "payments-api runs on GKE" | The whole team |
| Episodic | One report per closed incident: symptoms, root cause, fix | The whole team |

## Example

Three separate sessions of the same team:

> **Session 1:** payments-api runs on Cloud Run.
>
> **Session 2:** We moved payments-api to GKE last night.
>
> **Session 3:** Where does payments-api run now?
>
> **Assistant:** payments-api runs on GKE.

Each reply also shows which memories were used. For session 3:

```json
{
  "reply": "payments-api runs on GKE.",
  "memories_used": {
    "facts": [
      {
        "id": 104,
        "subject": "payments-api",
        "attribute": "runtime",
        "value": "GKE",
        "valid_from": "2026-12-28T01:46:16.563973+00:00"
      }
    ],
    "summary": "",
    "episodes": []
  }
}
```

The `facts` table keeps both values. Cloud Run has an end date, so only GKE is current.

## Run it

You need [uv](https://docs.astral.sh/uv/), an OpenAI API key, and two empty Postgres databases with pgvector available: one for the app and one for the tests. A free [Neon](https://neon.com) project works, with nothing to install locally.

1. Get the code and install the packages. uv also installs Python 3.15 if it is missing.

   ```shell
   git clone https://github.com/helloanuruddha/incident-memory.git
   cd incident-memory
   uv sync
   ```

2. Copy `.env.example` to `.env`, then fill in `DATABASE_URL`, `TEST_DATABASE_URL` and `OPENAI_API_KEY`.

3. Create the tables and start the app:

   ```shell
   uv run python -m scripts.init_db
   uv run uvicorn app.main:app --reload
   ```

4. Open <http://127.0.0.1:8000/docs> and try the example above: `POST /sessions` with a `team_id`, then `POST /sessions/{session_id}/chat` with a `message`. Use the same `team_id` for each new session. Facts are saved just after the reply, so wait a few seconds before the next session.

| Endpoint | Purpose |
|---|---|
| `POST /sessions` | Start a session |
| `POST /sessions/{session_id}/chat` | Send a message, get a reply and the memories used |
| `POST /sessions/{session_id}/close` | Close the incident and save a report about it |
| `GET /teams/{team_id}/facts` | See the current facts |
| `DELETE /teams/{team_id}/facts/{fact_id}` | Permanently delete a fact and its older versions |

Tests use a fake LLM, so they cost nothing. They refuse to run against the app's own database:

```shell
uv run pytest -q
```

The evaluation calls the paid API, uses the `DATABASE_URL` database and overwrites the files with the results:

```shell
uv run python -m evals.run
```

## Design decisions

**Why four layers?** Each kind of information needs different handling. A fact has one current value, so it must be replaced, not searched for. An incident is a story, so it is found by similarity. A long chat needs its newest messages word for word, but only the main points of the rest.

**Why keep old facts?** A change sets an end date on the old row and adds a new one, so the history stays. A unique index allows only one current value per team, subject and attribute, so the database itself prevents two "current" answers.

**Why Reciprocal Rank Fusion (RRF)?** Vector search finds the same problem in other words, and keyword search finds exact strings such as `ERR-5021`. Their scores are on different scales and cannot simply be added. RRF uses only the position in each list, so there is nothing to convert.

**Why do recency and importance count so little?** The final score is 0.97 relevance, 0.02 recency and 0.01 importance. RRF scores are very close together, so with bigger weights a weak match from today beat a perfect match from months ago. Now they mostly settle near-ties.

**Why no vector index?** A team has a few hundred incidents at most. Checking all of them is fast and never misses a match, while an approximate index can.

**Why write facts after the reply?** The user does not wait for a second model call, and a problem in the fact writer can never break the chat.

**Why plain SQL and no LLM framework?** The memory logic is the point of this project, so it stays visible in a few small files.

## Limitations

Evaluation:

- The scenario set is small and written by the author.
- The scripted chats use a fixed "Noted." as the assistant's reply, not real answers.
- Answers are scored with string checks, which can be wrong.

Memory and search:

- Incident search uses only the latest message, so "has this happened before?" works less well than naming the error.
- Search returns up to 3 incidents even when none really match. The prompt tells the model to ignore unrelated ones.
- The last 10 messages are always sent in full, so very long pastes can go over the token limit.
- Postgres full-text ranking is not true BM25.
- Deleting a fact does not remove it from old messages, summaries or incident reports.

Operations:

- Background tasks are lost if the server stops.
- There is no login, so `team_id` is trusted from the request.

## Future work

- A job queue for the memory writing, so no task is lost
- Login, with the team taken from the user's account
- Incident search that uses the whole conversation, with a minimum score
- A larger evaluation set that other people help to write, and that counts the tokens for writing memory
