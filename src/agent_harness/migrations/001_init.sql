CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at TIMESTAMPTZ,
    title TEXT,
    primary_model TEXT,
    consolidated_run_id INT
);

CREATE TABLE messages (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content TEXT,
    tool_calls JSONB,
    tool_call_id TEXT,
    token_count INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_time ON messages (conversation_id, created_at);

CREATE TABLE episodic_events (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
    message_id BIGINT REFERENCES messages(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding vector(768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX episodic_events_vec ON episodic_events
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE semantic_facts (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    embedding vector(768),
    source_url TEXT,
    source_conversation UUID,
    confidence REAL DEFAULT 0.5,
    hit_count INT DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX semantic_facts_vec ON semantic_facts
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE consolidation_runs (
    id SERIAL PRIMARY KEY,
    model TEXT,
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    conversations_processed INT,
    facts_written INT,
    facts_merged INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);