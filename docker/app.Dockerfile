# ─── Base stage ───────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install uv
RUN pip install uv

# Copy dependency files
COPY pyproject.toml ./

# Install all dependencies
RUN uv pip install --system -e ".[dev]"

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/

# Create uploads directory
RUN mkdir -p uploads

# ─── App stage (FastAPI) ───────────────────────────────────────────────────────
FROM base AS app

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ─── MCP Server stage ─────────────────────────────────────────────────────────
FROM base AS mcp

EXPOSE 8001

CMD ["python", "-m", "src.mcp.server"]

# ─── Streamlit UI stage ────────────────────────────────────────────────────────
FROM base AS ui

COPY app_ui/ ./app_ui/

EXPOSE 8501

CMD ["streamlit", "run", "app_ui/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
