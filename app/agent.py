"""High-level agent API for CLI, UI, and eval."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.config import AppConfig, get_config
from app.graph import build_graph
from app.ingest import get_vector_store, ingest_sources
from app.state import AgentState


def initial_state(question: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=question)],
        "documents": [],
        "is_verified": "",
        "grade_rationale": "",
        "retry_count": 0,
    }


def build_agent(
    project_id: str | None = None,
    config: AppConfig | None = None,
    *,
    skip_ingest: bool = False,
):
    """Return a compiled LangGraph app for a project collection."""
    cfg = config or get_config()
    pid = project_id or cfg.default_project

    if skip_ingest:
        vector_store = get_vector_store(pid, cfg)
    else:
        vector_store = ingest_sources(pid, config=cfg)

    retriever = vector_store.as_retriever(
        search_kwargs={"k": cfg.retrieval.top_k},
    )
    return build_graph(retriever, cfg)


def run_chat(
    question: str,
    project_id: str | None = None,
    config: AppConfig | None = None,
    *,
    app=None,
) -> AgentState:
    """Run one Q&A turn through the verified scholar graph."""
    compiled = app or build_agent(project_id, config, skip_ingest=True)
    return compiled.invoke(initial_state(question))
