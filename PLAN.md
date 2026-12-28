# Incident Memory: build plan

A small on-call assistant that remembers services, past incidents and fixes across sessions.
Built in 2-3 days with Claude CLI.

**What the repo must prove:** layered memory gives fewer stale answers than plain vector search, shown with measured numbers.

---

## Progress (last updated 2026-12-28)

- [x] Step 0: setup
- [x] Step 1: skeleton and database
- [x] Step 2: chat with working memory
- [x] Step 3: fact writer
- [x] Step 4: compaction
- [x] Step 5: save and search incidents
- [x] Step 6: evaluation
- [x] Step 7: README and CI
- [x] Step 8: final check
- [ ] After step 8: go through the evaluation again in detail, until every part of it is clear
- [ ] Step 9: public demo (9a, 9b, 9c)

### Start here next time

1. Go through the evaluation again in detail, until every part of it is clear.
2. Then start step 9a.

### Decisions made while building

- A closed session takes no new messages (409), so its saved report cannot become outdated.
- An incident report is written from all raw messages, not from the summary.
- If the summary and a fact disagree, the fact wins.
- Search weights are 0.97 relevance, 0.02 recency, 0.01 importance (first guess was 0.7 / 0.2 / 0.1), so an old perfect match is not pushed out by newer, weaker ones.

### Known limits, for the README

- The 11% stale answers of `vector_only` come from one scenario of nine (`update-08`), and past incidents were a tie between `vector_only` and `layered`.
- The evaluation uses fixed "Noted." replies in the scripted chats, and its token numbers leave out the memory writing.
- Incident search uses only the latest message, so "has this happened before?" works less well than naming the error.
- Search returns up to 3 incidents even when none match. The prompt tells the model to ignore unrelated ones.
- The last 10 messages are always sent in full, so very long pastes can go over the token limit.

---

## 1. Scope

| Build | Do not build |
|---|---|
| Chat API with 4 memory layers | Full web app |
| Fact writer: add, update, delete, ignore | User accounts or sign-up (the demo has one shared password) |
| Compaction with rolling summary | Reranker |
| Hybrid search + RRF + recency | Redis, Celery, job queue |
| Evaluation: 3 modes compared | LangChain, LangGraph or a memory library |
| README, tests, CI | Kubernetes, Terraform |
| Small public demo: one page, with a shared password and limits (step 9) | |

If an idea is not in the left column, it goes under "Future work" in the README.

## 2. Stack

| Part | Choice |
|---|---|
| Language | Python 3.15 |
| Package manager | uv (`pyproject.toml` + `uv.lock`) |
| API | FastAPI, with normal `def` endpoints |
| Database | Neon Postgres + pgvector (nothing to install locally) |
| DB driver | `psycopg[binary,pool]`, synchronous, plain SQL |
| LLM + embeddings | OpenAI API through the `openai` package |
| Tests | pytest with a fake LLM |
| CI | GitHub Actions with a pgvector service container |

- **Why synchronous:** psycopg's async mode does not work with the default event loop on Windows. Sync code avoids the problem and is simpler.
- **Another LLM provider is fine.** Only `llm.py` may import the provider's package, so only that file changes.

## 3. How it works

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

| Layer | Holds | Read by |
|---|---|---|
| Working | Recent raw messages of this session | `session_id` |
| Summary | Rolling summary of this session | `session_id` |
| Facts | "payments-api runs on GKE" | `team_id` |
| Episodic | One record per closed incident | Hybrid search within `team_id` |

Facts and incidents belong to a **team**, so one session can use what another session learned.

## 4. Folder structure

```text
incident-memory/
├── CLAUDE.md
├── PLAN.md
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml       # dependencies
├── uv.lock              # exact versions, written by uv
├── .python-version
├── schema.sql
├── app/
│   ├── main.py          # FastAPI routes
│   ├── config.py        # settings from environment
│   ├── db.py            # connection pool
│   ├── llm.py           # generate(), generate_json(), embed()
│   ├── chat.py          # read path: load memory, build prompt, reply
│   └── memory/
│       ├── facts.py     # fact writer
│       ├── compact.py   # rolling summary
│       └── episodes.py  # save and search incidents
├── scripts/init_db.py
├── evals/
│   ├── scenarios.json
│   └── run.py
├── tests/
└── .github/workflows/ci.yml
```

## 5. Database: `schema.sql`

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sessions (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id         text NOT NULL,
    summary         text NOT NULL DEFAULT '',
    summarized_upto bigint NOT NULL DEFAULT 0,  -- last message id in the summary
    closed_at       timestamptz,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    team_id    text NOT NULL,
    role       text NOT NULL CHECK (role IN ('user', 'assistant')),
    content    text NOT NULL,
    embedding  vector(768),                     -- filled only by the vector_only eval mode
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_session_idx ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS facts (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    team_id           text NOT NULL,
    subject           text NOT NULL,            -- 'payments-api'
    attribute         text NOT NULL,            -- 'runtime'
    value             text NOT NULL,            -- 'GKE'
    source_message_id bigint REFERENCES messages(id) ON DELETE SET NULL,
    valid_from        timestamptz NOT NULL DEFAULT now(),
    valid_to          timestamptz               -- NULL means current
);
-- Only one current value for each subject + attribute
CREATE UNIQUE INDEX IF NOT EXISTS facts_current_idx
    ON facts (team_id, subject, attribute) WHERE valid_to IS NULL;

CREATE TABLE IF NOT EXISTS episodes (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    team_id     text NOT NULL,
    session_id  uuid UNIQUE REFERENCES sessions(id) ON DELETE CASCADE,
    title       text NOT NULL,
    content     text NOT NULL,                  -- symptoms, root cause, fix
    importance  real NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    embedding   vector(768) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS
                (to_tsvector('english', title || ' ' || content)) STORED,
    occurred_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS episodes_team_idx ON episodes (team_id);
CREATE INDEX IF NOT EXISTS episodes_tsv_idx ON episodes USING gin (tsv);
```

There is no vector index on purpose. With a few hundred incidents per team, an exact scan is fast and has perfect recall.

## 6. API

| Endpoint | Purpose |
|---|---|
| `POST /sessions` | Start a session. Body: `team_id` |
| `POST /sessions/{id}/chat` | Send a message, get a reply and the memories used |
| `POST /sessions/{id}/close` | Close the incident and save it as an episode |
| `GET /teams/{team_id}/facts` | See the current facts |
| `DELETE /teams/{team_id}/facts/{id}` | Permanently delete a fact and its older versions |

The chat reply includes `memories_used`, so a demo shows *why* the assistant answered that way.

---

## 7. How to work with Claude CLI

1. Do **one step at a time**. Never ask it to build the whole plan.
2. Start each step in plan mode (press `Shift+Tab` until it shows) and read the plan before approving.
3. Run the "Done when" check yourself.
4. Read the diff. You must be able to explain every line.
5. Commit, then run `/clear` before the next step.

### `CLAUDE.md`

The working rules and commands live in [CLAUDE.md](CLAUDE.md).

### `.claude/settings.json`

This blocks Claude from opening your secrets file:

```json
{
  "permissions": {
    "deny": ["Read(./.env)"]
  }
}
```

It is a safety net, not a full guarantee: a script that Claude runs can still load `.env`. Keep only this project's low-value keys there.

---

## 8. Steps

### Day 1: a chat that remembers facts

#### Step 0. Setup, by hand (about 45 min)

- [ ] Create an empty public GitHub repo and clone it
- [ ] Add `.gitignore` containing `.env`, `.venv/` and `__pycache__/`, and **commit it first**
- [ ] Create a Neon project in the region closest to you
- [ ] In Neon, create two databases: `incident_memory` and `incident_memory_test`
- [ ] Have an OpenAI API key with credit
- [ ] Create `.env` (never commit it):

```text
DATABASE_URL=...
TEST_DATABASE_URL=...
OPENAI_API_KEY=...
CHAT_MODEL=gpt-6-luna
EMBED_MODEL=text-embedding-3-small
EMBED_DIM=768
```

- [ ] Add `PLAN.md`, `CLAUDE.md` and `.claude/settings.json`

#### Step 1. Skeleton and database (about 1.5 h)

> Read PLAN.md. Do step 1 only: the uv project (pyproject.toml, uv.lock), config.py, db.py, schema.sql, scripts/init_db.py, and main.py with GET /health that runs SELECT 1. Copy the schema from section 5 exactly. Tests must use TEST_DATABASE_URL and refuse to run if it is missing or equal to DATABASE_URL.

**Done when:** the tables exist in Neon, `/health` returns OK and `pytest` passes.

#### Step 2. Chat with working memory (about 2 h)

> Do step 2 only: llm.py with generate(), generate_json() and embed(), a FakeLLM for tests, POST /sessions and POST /sessions/{id}/chat. The prompt contains system instructions plus this session's messages with id greater than summarized_upto. Check the provider's current docs for the API. embed() must request EMBED_DIM dimensions.

**Done when:** it can answer "what did I just say?" in the same session, and forgets in a new one.

#### Step 3. Fact writer (about 3 h)

> Do step 3 only: memory/facts.py, following the rules in PLAN.md step 3. Run it with FastAPI BackgroundTasks after the reply. Add current facts to the chat prompt, plus the two facts endpoints. Test all four actions, and test that one team can never read or delete another team's facts.

Rules for the writer:

- Input: the new user message, the last few turns for context, and the team's current facts
- Take facts only from what the **user** said, never from the assistant's own reply
- Output: a JSON list, validated with Pydantic:

```json
[{"action": "update", "subject": "payments-api", "attribute": "runtime", "value": "GKE"}]
```

| Action | What the code does |
|---|---|
| `add` | Insert a new row |
| `update` | In one transaction: set `valid_to` on the current row, insert the new row |
| `delete` | Set `valid_to` on the current row |
| `ignore` | Nothing. An empty list is the usual result |

- Reuse existing subject and attribute names, so "platform" is not stored beside "runtime"
- Preferred attributes: `runtime`, `region`, `database`, `owner`, `depends_on`, `alert_channel`
- For a list such as `depends_on`, store the full list as one value and update it
- Treat `add` on an existing key as `update`
- Take a per-team lock while writing, so two quick messages cannot update the same fact at once
- If the JSON is invalid, retry once, then log it and skip. The chat must never fail because of the writer

**Done when:** you say "payments-api runs on Cloud Run", open a **new session**, say "we moved payments-api to GKE", and a third session answers "GKE". The table must hold both rows, with only GKE current.

---

### Day 2: long chats and past incidents

#### Step 4. Compaction (about 2 h)

> Do step 4 only: memory/compact.py, following PLAN.md step 4. Run it after the fact writer in the same background task. Test it with FakeLLM and a low threshold.

1. Trigger when the unsummarized messages pass about 3,000 tokens (estimate: characters / 4)
2. Keep the last 10 messages raw. The older ones are "leaving"
3. New summary = old summary + leaving messages
4. Save the summary and `summarized_upto` in one transaction, and only if `summarized_upto` has not changed since you read it. This prevents two requests from compacting twice
5. Never delete the raw messages

The summary always uses these headings: **Problem, Tried so far, Findings, Decisions, Open questions**.

The fact writer already runs after every message, so no second fact check is needed here.

**Done when:** a 40-message chat still knows a detail from message 3, and the prompt stays within budget.

#### Step 5. Save and search incidents (about 3 h)

> Do step 5 only: memory/episodes.py and POST /sessions/{id}/close. Use the hybrid search SQL from PLAN.md step 5, then rescore in Python. Test that an exact error code is found, that a newer incident beats an equally relevant older one, and that teams are isolated.

**Closing a session:** the LLM writes a title, content (symptoms, root cause, fix) and an importance from 0 to 1. Embed title + content and save. Closing twice must not create two episodes.

**Search SQL:**

```sql
WITH q AS (
    SELECT %(embedding)s::vector AS emb,
           replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS tsq
),
vec AS (
    SELECT e.id, row_number() OVER (ORDER BY e.embedding <=> q.emb) AS rnk
    FROM episodes e, q
    WHERE e.team_id = %(team_id)s
    ORDER BY rnk LIMIT 20
),
kw AS (
    SELECT e.id, row_number() OVER (ORDER BY ts_rank_cd(e.tsv, q.tsq) DESC, e.id) AS rnk
    FROM episodes e, q
    WHERE e.team_id = %(team_id)s AND e.tsv @@ q.tsq
    ORDER BY rnk LIMIT 20
)
SELECT e.id, e.title, e.content, e.importance, e.occurred_at,
       (coalesce(1.0 / (60 + vec.rnk), 0) + coalesce(1.0 / (60 + kw.rnk), 0))::float8 AS rrf
FROM vec
FULL OUTER JOIN kw USING (id)
JOIN episodes e USING (id)
ORDER BY rrf DESC;
```

`plainto_tsquery` normally requires **every** word to match, which fails for full questions. The `replace` changes AND to OR.

**Rescore in Python:**

```python
relevance = rrf / (2 / 61)            # scale to 0..1; RRF scores are tiny
recency = 0.5 ** (age_days / 90)      # halves every 90 days
final = 0.97 * relevance + 0.02 * recency + 0.01 * importance
```

Keep the top 3. RRF scores are close together (first place 1.00, fourth place 0.95), so recency and importance get small weights. With larger ones, a weak match from today beats a perfect match from 90 days ago.

**Done when:** a new session asking "have we seen ERR-5021 before?" returns the old incident and its fix.

---

### Day 3: prove it and present it

#### Step 6. Evaluation (about 3 h)

This is the most important step: it shows whether the project works. Do not skip it.

> Do step 6 only: evals/scenarios.json with 18 scenarios and evals/run.py. Follow PLAN.md step 6. Run the memory writer synchronously, use a fresh team_id for each scenario and mode, and write the results as a Markdown table to evals/results.md.

**Compare three modes, with the same chat model and questions:**

| Mode | What it gets |
|---|---|
| `none` | Current session only |
| `vector_only` | Current session + top 5 past messages by similarity, each with its date |
| `layered` | The full system |

The dates keep the baseline fair: without them it could not tell old from new.

**Scenarios: 9 update, and 3 of each other type.** Update gets more because the stale-answer number depends on it.

| Type | Example |
|---|---|
| Recall | Fact given in session 1, asked in session 2 |
| Update | Cloud Run, later GKE. "Where does it run now?" |
| Past incident | Same error code or the same symptom in other words |
| Long chat | Early detail asked after compaction |

**Scoring uses plain string checks, not an LLM judge:**

```json
{
  "id": "update-01",
  "type": "update",
  "sessions": [
    ["payments-api runs on Cloud Run."],
    ["We moved payments-api to GKE last night."]
  ],
  "question": "Where does payments-api run now? Answer with the platform name only.",
  "must_contain": ["GKE"],
  "must_not_contain": ["Cloud Run"]
}
```

**Metrics:** correct answers (%), stale answers (%, update scenarios only) and average prompt tokens per question.

Run every mode 3 times and report the average. Check a few answers by hand, because string checks can be wrong.

**Done when:** `evals/results.md` has a table with real numbers. If `layered` does not win somewhere, report that and explain why.

#### Step 7. README and CI (about 2.5 h)

> Do step 7 only: README.md and .github/workflows/ci.yml. CI runs pytest against a pgvector service container with FakeLLM and needs no API keys. Take the README numbers only from evals/results.md.

README order:

1. One sentence: what it is
2. The results table
3. The diagram from section 3
4. A short example: the Cloud Run to GKE conversation
5. How to run it
6. Design decisions: why four layers, why RRF, why no vector index, why old facts are kept
7. Limitations and future work

Limitations to state openly:

- The evaluation set is small and written by the author
- Postgres full-text ranking is not true BM25
- Background tasks are lost if the server stops. Production would use a job queue
- There is no login, so `team_id` is trusted from the request
- Deleting a fact does not remove it from old messages, summaries or episodes

**Done when:** CI is green, and the README's run steps work from a fresh clone.

#### Step 8. Final check (about 30 min)

- [x] `git log --all --full-history -- .env` prints nothing
- [x] No real company names, services or incidents
- [x] You can explain each file without looking at notes
- [x] The repo has a description and topics, and is pinned on your GitHub profile

#### Step 9. Public demo

**Goal:** in an interview, open one link, give the interviewer a username and password, and show the assistant remembering a change across sessions, without risking the OpenAI credit or another visitor's data.

Build one part at a time. Stop after each part for review.

**Decisions**

| Question | Choice | Why |
|---|---|---|
| Who can open it? | Anyone with one shared username and password, using HTTP Basic Auth | Keeps strangers and bots away from the OpenAI credit. The browser shows the login box, so there is no login page or user table to build |
| Who is the visitor? | A random team id in a secure, `HttpOnly` cookie | Interviewers share one login, so the cookie keeps their chats apart. Nobody can choose or guess another team |
| How is cost limited? | The password, a daily limit for the whole demo, and prepaid OpenAI credit | The daily limit still protects the credit if the password is passed on |
| When are facts saved? | Still after the reply, with Cloud Run's CPU always on (`--no-cpu-throttling`) | By default the CPU is cut after the reply, and the fact writer could stall |
| What is the page made with? | One static HTML file, served by FastAPI | No build tools and no second app to deploy |
| Which database? | A separate Neon database, `incident_memory_demo` | Visitors never touch the development or test data |

##### Step 9a. Demo mode and limits

> Do step 9a only: a DEMO_MODE setting, off by default, with the shared password, the visitor cookie and the limits. With it off, the API must behave exactly as it does now. Test with FakeLLM.

- Every route except `/health` asks for the username and password. `/health` stays open for the deploy check
- `DEMO_USERNAME` and `DEMO_PASSWORD` come from settings and are compared with `secrets.compare_digest`. In demo mode the app refuses to start if either is missing
- The team comes from the cookie, never from the request
- A session that belongs to another visitor returns 404
- `/teams/{team_id}/...` and `/docs` are turned off. The page uses its own routes, which read the team from the cookie
- First limits, kept in settings: 500 characters per message, 200 messages per day in total
- Closing an incident also calls the LLM, so it counts as a message
- The daily counter lives in a new `demo_usage` table and goes up in one SQL statement **before** the LLM call, so requests at the same time cannot pass the limit
- Over the limit: status 429 with a friendly message
- A new visitor gets 3 made-up past incidents, with embeddings saved in the repo, so a visit costs nothing until the first message

**Done when:** tests show that a missing or wrong password gets 401, that visitors cannot see each other's data, that the daily limit holds when requests arrive together, and that all old tests still pass.

##### Step 9b. The page

> Do step 9b only: app/static/index.html, one page in plain HTML, CSS and JavaScript, served at / in demo mode.

- Left: the chat, with "New session" and "Close incident" buttons
- Right: current facts, and the memories used for the last reply
- Facts are saved after the reply, so the page checks for changes for a few seconds and shows "saving memory..."
- Example messages to click, so an interviewer does not have to invent one
- A note: demo with made-up data, do not enter real information. A link to the repo
- Show all user and model text as plain text, never as HTML, so a message cannot run code in the page
- Works on a phone

**Done when:** on the local app, "runs on Cloud Run", a new session with "moved to GKE", and a third session answers "GKE", with the facts panel showing the change.

##### Step 9c. Deploy

> Do step 9c only: Dockerfile and .github/workflows/deploy.yml, following the working setup of incident-copilot. Docker runs only in GitHub Actions, never on this machine. Deploy only after the tests pass.

By hand first:

- [ ] Create the `incident_memory_demo` database in Neon
- [ ] Create a separate OpenAI project and key for the demo, with a small prepaid credit and auto-recharge off
- [ ] Choose a username and a long random password for the demo
- [ ] Put the key, the database URL and the demo password in Google Secret Manager
- [ ] Allow this repo to deploy with Workload Identity Federation, and add the GitHub repository variables

Cloud Run settings: 0 to 1 instances, 512 MB, CPU always on, `DEMO_MODE=true`, secrets from Secret Manager. A check of `/health` runs after each deploy.

Then:

- [ ] Check that the public link does not open without the password
- [ ] Try the full example on the public link, from a phone and a private browser window
- [ ] Check on the public link that the limit message appears
- [ ] Add the link, the video and "ask me for access" to the README, never the password
- [ ] Change the portfolio card to "Live" and add the demo link and the video
- [ ] Record a one-minute video of the demo, for people without the password and as a backup for interviews

**Done when:** a new visitor with the password can finish the example on the public link without help.

**Known limits:** the first visit after a quiet time is slow, because Cloud Run and Neon both sleep. Open the link a few minutes before an interview. People without the password can only watch the video. Change the password after an interview if needed.

---

## 9. If you run out of time

Cut in this order:

1. The keyword half of the search (keep vector search + recency)
2. Compaction, plus its eval scenarios
3. CI

**Never cut:** the fact writer, the evaluation or the README. Those three make a complete project.
