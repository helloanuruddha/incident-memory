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
