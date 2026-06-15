"""
LangGraph workflow assembly — the main graph connecting all agents.

Graph topology:
    START → router → [route_after_router]
                       ├── "retrieve"  → retrieval → [should_skip_rerank]
                       │                              ├── "rerank" → reranker → answer → guardrail → END
                       │                              └── "answer" → answer → guardrail → END
                       ├── "tool"      → tool_agent → retrieval → reranker → answer → guardrail → END
                       └── "answer"    → answer → guardrail → END
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.agents.answer_agent import AnswerAgent
from src.agents.guardrail_agent import GuardrailAgent
from src.agents.reranker_agent import RerankerAgent
from src.agents.retrieval_agent import RetrievalAgent
from src.agents.tool_agent import ToolAgent
from src.graph.edges import route_after_guardrail, route_after_router, should_skip_rerank
from src.graph.router import QueryRouter
from src.graph.state import GraphState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_graph():
    """
    Build and compile the LangGraph StateGraph.

    Returns a compiled graph ready for invocation.
    """
    # ── Instantiate agents ────────────────────────────────────────────────────
    router = QueryRouter()
    retrieval = RetrievalAgent()
    reranker = RerankerAgent()
    answer = AnswerAgent()
    guardrail = GuardrailAgent()
    tool = ToolAgent()

    # ── Build graph ───────────────────────────────────────────────────────────
    workflow = StateGraph(GraphState)

    # Add nodes
    workflow.add_node("router", router.run)
    workflow.add_node("retrieve", retrieval.run)
    workflow.add_node("rerank", reranker.run)
    workflow.add_node("answer", answer.run)
    workflow.add_node("guardrail", guardrail.run)
    workflow.add_node("tool", tool.run)

    # Entry point
    workflow.add_edge(START, "router")

    # Router → branch
    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "retrieve": "retrieve",
            "answer": "answer",
            "tool": "tool",
        },
    )

    # Tool → retrieval (for MVP, tool queries still retrieve)
    workflow.add_edge("tool", "retrieve")

    # Retrieval → rerank or skip to answer
    workflow.add_conditional_edges(
        "retrieve",
        should_skip_rerank,
        {
            "rerank": "rerank",
            "answer": "answer",
        },
    )

    # Rerank → answer
    workflow.add_edge("rerank", "answer")

    # Answer → guardrail
    workflow.add_edge("answer", "guardrail")

    # Guardrail → end
    workflow.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"end": END},
    )

    # Compile
    compiled = workflow.compile()
    logger.info("LangGraph workflow compiled successfully")
    return compiled


@lru_cache(maxsize=1)
def get_graph():
    """Singleton compiled graph. Safe to call from anywhere."""
    return build_graph()
