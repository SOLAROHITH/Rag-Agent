"""
FastAPI application entry point.
Mounts all routes, middleware, and manages lifespan startup/shutdown.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.api.middleware import RequestIDMiddleware, TimingMiddleware, add_cors_middleware
from src.api.routes import router
from src.graph.graph import get_graph
from src.observability.langfuse import get_langfuse_client
from src.retrieval.vector_store import QdrantStore
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_root_logger

cfg = get_config()
setup_root_logger(
    level=cfg.app.get("log_level", "INFO"),
    env=cfg.app.get("environment", "development"),
)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — runs startup initialization and graceful shutdown."""
    logger.info("=" * 60)
    logger.info(f" Starting {cfg.app.get('name', 'RAG Agent Platform')} v{cfg.app.get('version', '0.1.0')}")
    logger.info(f" Environment: {cfg.app.get('environment', 'development')}")
    logger.info("=" * 60)

    # Pre-compile LangGraph (avoids cold start on first request)
    logger.info("Pre-compiling LangGraph workflow...")
    get_graph()
    logger.info("LangGraph workflow ready")

    # Verify Qdrant connectivity
    store = QdrantStore()
    qdrant_ok = await store.health_check()
    if qdrant_ok:
        logger.info("Qdrant connected ✓")
    else:
        logger.warning("Qdrant unreachable — retrieval will fail until Qdrant is available")

    # Initialize Langfuse
    lf = get_langfuse_client()
    if lf:
        logger.info("Langfuse observability enabled ✓")
    else:
        logger.warning("Langfuse not configured — tracing disabled")

    logger.info("API ready — accepting requests")
    yield

    # Shutdown
    logger.info("Shutting down...")
    if lf:
        try:
            lf.flush()
        except Exception:
            pass
    logger.info("Shutdown complete")


# ── App factory ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Agent Platform",
        description=(
            "Production-style multi-agent RAG chatbot with LangGraph orchestration, "
            "Qdrant vector search, MCP tooling, and Langfuse observability."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Middleware (order matters — outermost executes first)
    add_cors_middleware(app)
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(TimingMiddleware)

    # Routes
    app.include_router(router, prefix="")

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=cfg.server.get("host", "0.0.0.0"),
        port=cfg.server.get("port", 8000),
        reload=cfg.server.get("reload", True),
        workers=cfg.server.get("workers", 1),
    )
