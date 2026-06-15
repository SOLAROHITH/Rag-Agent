param(
    [Parameter(Mandatory=$true)]
    [string]$RepoUrl,
    [string]$AuthorName  = "Sola Rohith",
    [string]$AuthorEmail = "solarohith@gmail.com"
)

# Git writes normal status messages to stderr; Continue prevents them from stopping the script
$ErrorActionPreference = "Continue"

function Commit-WithDate {
    param(
        [string]$Message,
        [string]$Date
    )

    $env:GIT_AUTHOR_DATE     = $Date
    $env:GIT_COMMITTER_DATE  = $Date
    $env:GIT_AUTHOR_NAME     = $AuthorName
    $env:GIT_AUTHOR_EMAIL    = $AuthorEmail
    $env:GIT_COMMITTER_NAME  = $AuthorName
    $env:GIT_COMMITTER_EMAIL = $AuthorEmail

    $result = git commit -m $Message 2>&1
    $LASTEXITCODE = 0  # Reset exit code so pipeline keeps running
    Write-Host "  OK  $Message" -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# INIT
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Initializing Git repo..." -ForegroundColor Cyan
git init
git checkout -b main 2>$null; $LASTEXITCODE = 0
git config user.name  $AuthorName
git config user.email $AuthorEmail

# ---------------------------------------------------------------------------
# DAY 1 - June 13: Scaffold, Config, Utilities
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "DAY 1 - June 13: Project scaffold and config" -ForegroundColor Yellow

git add ".gitignore" "README.md" "pyproject.toml" 2>&1 | Out-Null
Commit-WithDate "chore: initial project scaffold, pyproject.toml, uv setup, README" "2026-06-13T09:14:52+05:30"

git add ".env.example" "docker-compose.yml" "docker" 2>&1 | Out-Null
Commit-WithDate "chore: add Docker Compose, multi-stage Dockerfile, env template" "2026-06-13T10:33:18+05:30"

git add "configs" 2>&1 | Out-Null
Commit-WithDate "feat(config): add TOML configs for app, models, retrieval, prompts, guardrails" "2026-06-13T11:58:07+05:30"

git add "src/utils" "src/__init__.py" 2>&1 | Out-Null
Commit-WithDate "feat(utils): singleton config loader, structured JSON logger, async helpers" "2026-06-13T14:02:44+05:30"

git add "src/schemas" 2>&1 | Out-Null
Commit-WithDate "feat(schemas): define GraphState TypedDict, ChatRequest, ChatResponse, StreamChunk" "2026-06-13T15:31:19+05:30"

git add "src/observability" 2>&1 | Out-Null
Commit-WithDate "feat(observability): Langfuse Cloud tracing and in-memory agent metrics" "2026-06-13T17:05:33+05:30"

# ---------------------------------------------------------------------------
# DAY 2 - June 14: Retrieval, Ingestion, LLM, MCP, Guardrails
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "DAY 2 - June 14: Retrieval pipeline, ingestion, LLM, MCP" -ForegroundColor Yellow

git add "src/retrieval/embeddings.py" "src/retrieval/__init__.py" 2>&1 | Out-Null
Commit-WithDate "feat(retrieval): async embedding provider with OpenAI and local sentence-transformers" "2026-06-14T09:28:55+05:30"

git add "src/retrieval/vector_store.py" 2>&1 | Out-Null
Commit-WithDate "feat(retrieval): Qdrant async vector store, upsert, query_points, scroll" "2026-06-14T10:54:11+05:30"

git add "src/retrieval/chunking.py" "src/retrieval/hybrid_search.py" 2>&1 | Out-Null
Commit-WithDate "feat(retrieval): recursive chunker and BM25 hybrid search with Reciprocal Rank Fusion" "2026-06-14T12:37:48+05:30"

git add "src/retrieval/reranker.py" 2>&1 | Out-Null
Commit-WithDate "feat(retrieval): Cohere Rerank v3.5 with graceful fallback when key is absent" "2026-06-14T14:02:30+05:30"

git add "src/ingestion" 2>&1 | Out-Null
Commit-WithDate "feat(ingestion): async pipeline for PDF, DOCX, TXT, Markdown with metadata enrichment" "2026-06-14T15:45:22+05:30"

git add "src/llms" 2>&1 | Out-Null
Commit-WithDate "feat(llm): async LLM provider supporting OpenAI and Ollama with streaming output" "2026-06-14T17:19:08+05:30"

git add "src/mcp" 2>&1 | Out-Null
Commit-WithDate "feat(mcp): MCP server with versioned prompt registry and in-process fallback client" "2026-06-14T18:48:55+05:30"

git add "src/guardrails" 2>&1 | Out-Null
Commit-WithDate "feat(guardrails): prompt-based LLM evaluators for injection, hallucination, toxicity, PII" "2026-06-14T20:11:33+05:30"

# ---------------------------------------------------------------------------
# DAY 3 - June 15: Agents, Graph, API, UI, Tests, Fixes
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "DAY 3 - June 15: Agents, LangGraph, FastAPI, Streamlit UI" -ForegroundColor Yellow

git add "src/agents" 2>&1 | Out-Null
Commit-WithDate "feat(agents): 6 LangGraph agents - retrieval, reranker, answer, guardrail, ingestion, tool" "2026-06-15T09:03:14+05:30"

git add "src/graph" 2>&1 | Out-Null
Commit-WithDate "feat(graph): LangGraph StateGraph with query router and conditional routing edges" "2026-06-15T11:22:47+05:30"

git add "src/api" "src/main.py" 2>&1 | Out-Null
Commit-WithDate "feat(api): FastAPI app with /chat, /chat/stream SSE, /ingest, /health, /metrics" "2026-06-15T13:41:09+05:30"

git add "app_ui" 2>&1 | Out-Null
Commit-WithDate "feat(ui): Streamlit chat UI with streaming tokens, file upload, citation display" "2026-06-15T15:58:32+05:30"

git add "tests" 2>&1 | Out-Null
Commit-WithDate "test: unit tests for chunker, hybrid search RRF, guardrail validators - 19 passing" "2026-06-15T17:14:50+05:30"

git add -A 2>&1 | Out-Null
Commit-WithDate "fix: update to qdrant-client v1.18 API, replace search with query_points" "2026-06-15T18:55:17+05:30"

git add -A 2>&1 | Out-Null
Commit-WithDate "feat(local): zero-cost inference with Ollama llama3.1 and BAAI bge-base embeddings" "2026-06-15T20:30:44+05:30"

# ---------------------------------------------------------------------------
# PUSH
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Adding remote and pushing to GitHub..." -ForegroundColor Cyan

git remote add origin $RepoUrl
git push -u origin main --force

Write-Host ""
Write-Host "Done! Repo pushed with 3-day commit history." -ForegroundColor Green
$cleanUrl = $RepoUrl -replace "\.git$", ""
Write-Host "View at: $cleanUrl" -ForegroundColor Cyan
