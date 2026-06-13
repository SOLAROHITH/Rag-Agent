# RAG Agent Platform

> Production-style multi-agent RAG chatbot with **LangGraph orchestration**, **Qdrant vector search**, **MCP tooling**, **Langfuse observability**, and **Streamlit UI** — deployable with a single `docker-compose up`.

![Architecture](https://img.shields.io/badge/architecture-multi--agent-purple)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-orange)

---

## Architecture

```
User Query
    ↓
[FastAPI]
    ↓
[Input Guardrail — Injection Check]
    ↓
[LangGraph Workflow]
    ├─ Query Router (gpt-4.1-mini)
    ├─ Retrieval Agent (Qdrant dense + BM25 hybrid, RRF merged)
    ├─ Reranker Agent (Cohere Rerank v3.5, top-20 → top-5)
    ├─ Answer Agent (gpt-4.1, grounded response + citations)
    └─ Guardrail Agent (hallucination + toxicity + PII checks)
    ↓
[Langfuse — full trace of every agent]
    ↓
Response
```

**MCP Server** runs alongside the API, serving versioned prompt templates and config values.

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + uvicorn |
| Agent Orchestration | LangGraph |
| LLM | OpenAI GPT-4.1 |
| Embeddings | text-embedding-3-large (3072d) |
| Vector DB | Qdrant |
| Reranker | Cohere Rerank v3.5 |
| Hybrid Search | BM25 (rank_bm25) + RRF |
| Observability | Langfuse Cloud |
| Guardrails | Prompt-based (LLM evaluators) |
| Tool Protocol | MCP (custom HTTP server) |
| UI | Streamlit |
| Packaging | uv |
| Deployment | Docker Compose |

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — `pip install uv`
- Docker + Docker Compose
- API keys (see below)

### 2. Clone & Configure

```bash
# Copy env template
cp .env.example .env

# Fill in your keys
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

### 3. Docker Compose (Recommended)

```bash
docker-compose up --build
```

Services start at:
- **FastAPI API** → http://localhost:8000
- **API Docs** → http://localhost:8000/docs
- **Streamlit UI** → http://localhost:8501
- **MCP Server** → http://localhost:8001
- **Qdrant Dashboard** → http://localhost:6333/dashboard

### 4. Local Development (No Docker)

```bash
# Install dependencies
uv pip install -e ".[dev]"

# Start Qdrant (Docker only for the DB)
docker run -p 6333:6333 qdrant/qdrant

# Start MCP server
python -m src.mcp.server

# Start FastAPI
python -m src.main

# Start Streamlit UI
streamlit run app_ui/streamlit_app.py
```

---

## API Endpoints

### Chat

```http
POST /chat
Content-Type: application/json

{
  "query": "How does LangGraph handle state?",
  "collection_name": "rag_documents"
}
```

**Response:**
```json
{
  "query": "How does LangGraph handle state?",
  "response": "LangGraph handles state via a TypedDict called GraphState...",
  "citations": [{"source": "langgraph_docs.pdf", "page": "4"}],
  "query_type": "factual",
  "trace_id": "abc-123",
  "guardrail_passed": true,
  "latency_ms": 1243.5
}
```

### Streaming Chat

```http
POST /chat/stream
```

Returns SSE stream with chunks: `{"type": "token", "content": "..."}`

### Ingest Document

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf" \
  -F "collection_name=rag_documents"
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Metrics

```bash
curl http://localhost:8000/metrics
```

---

## Document Ingestion

**Supported formats:** PDF, DOCX, TXT, Markdown

**Ingestion flow:**
```
Upload → Load → Clean → Chunk (800 chars, 150 overlap) → Enrich Metadata → Embed → Qdrant
```

**Via Streamlit:** Use the sidebar file uploader.  
**Via API:** `POST /ingest` with multipart form.

---

## Configuration

All config lives in `configs/` — **never hardcoded**:

| File | Purpose |
|---|---|
| `app.toml` | Server settings, environment |
| `models.toml` | LLM model, embedding model, reranker |
| `retrieval.toml` | `top_k`, `chunk_size`, hybrid search weights |
| `prompts.toml` | All versioned prompt templates |
| `guardrails.toml` | Thresholds and action policies |

---

## Observability

Every agent records a span to **Langfuse Cloud**:

```
📊 Langfuse Trace: "chat-request"
  ├── query-router       (14ms)
  ├── retrieval-agent    (312ms)
  ├── reranker-agent     (180ms)
  ├── answer-agent       (890ms)
  └── guardrail-agent    (440ms)
```

Tracks: latency, token usage, input/output, errors.

---

## MCP (Model Context Protocol)

The MCP server (`src/mcp/server.py`) exposes:

| Tool | Endpoint | Purpose |
|---|---|---|
| `get_prompt` | `POST /tools/get_prompt` | Fetch versioned prompt |
| `list_prompts` | `POST /tools/list_prompts` | List all prompts |
| `get_config` | `POST /tools/get_config` | Read config values |
| `reload_prompts` | `POST /tools/reload_prompts` | Hot-reload prompts |

Agents call the MCP server via `MCPClient`, with **in-process fallback** if the server is unreachable.

---

## Guardrails (Prompt-Based)

All 4 checks use LLM evaluators (no external guardrail library needed):

| Check | Stage | Action |
|---|---|---|
| Prompt Injection | Input | Block |
| Toxicity | Output | Block |
| PII Leakage | Output | Block |
| Hallucination | Output | Warn (logged to Langfuse) |

Configure thresholds in `configs/guardrails.toml`.

---

## Running Tests

```bash
uv run pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Project Structure

```
rag-agent-platform/
├── configs/          # TOML configuration files
├── src/
│   ├── main.py       # FastAPI entry point
│   ├── api/          # Routes, middleware, dependencies
│   ├── graph/        # LangGraph workflow assembly
│   ├── agents/       # 6 agent implementations
│   ├── retrieval/    # Embeddings, Qdrant, BM25, reranker
│   ├── ingestion/    # Document loaders + pipeline
│   ├── mcp/          # MCP server + client + tools
│   ├── guardrails/   # Prompt-based validators
│   ├── llms/         # LLM provider + prompt builder
│   ├── observability/# Langfuse tracing + metrics
│   ├── schemas/      # Pydantic models
│   └── utils/        # Config, logger, helpers
├── app_ui/           # Streamlit chat interface
├── tests/            # Unit + integration tests
├── docker/           # Dockerfiles
└── docker-compose.yml
```

---

## Post-MVP Roadmap

- [ ] Conversational memory (LangGraph checkpointing)
- [ ] Adaptive retrieval (self-query + metadata filters)
- [ ] Self-reflection / evaluator agent
- [ ] Graph RAG (entity-based traversal)
- [ ] Multi-modal ingestion (images, tables)
- [ ] Semantic caching
- [ ] Multi-tenant auth
- [ ] Kubernetes deployment

---

## License

MIT
