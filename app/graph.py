"""LangGraph nodes and graph assembly."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph

from app.chains import GRADER_PROMPT, build_chains
from app.config import AppConfig, get_config
from app.state import AgentState

_retriever = None
_research_chain = None
_grader_llm = None
_rewrite_chain = None
_max_retries = 2


def _last_human_content(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content
    return messages[-1].content


def retrieve_node(state: AgentState) -> dict:
    question = _last_human_content(state["messages"])

    if state.get("is_verified") == "no" and state.get("grade_rationale"):
        question = _rewrite_chain.invoke(
            {"question": question, "rationale": state["grade_rationale"]}
        )
        updates: dict = {"messages": [HumanMessage(content=question)]}
    else:
        updates = {}

    retrieved_docs = _retriever.invoke(question)
    updates["documents"] = [doc.page_content for doc in retrieved_docs]
    return updates


def generate_node(state: AgentState) -> dict:
    context = "\n\n".join(state["documents"])
    question = _last_human_content(state["messages"])
    answer = _research_chain.invoke({"context": context, "question": question})
    return {"messages": [AIMessage(content=answer)]}


def grade_generation_node(state: AgentState) -> dict:
    answer = state["messages"][-1].content
    documents = "\n\n".join(state["documents"])
    grade = _grader_llm.invoke(
        GRADER_PROMPT.format_messages(documents=documents, answer=answer)
    )
    updates: dict = {
        "is_verified": grade.binary_score,
        "grade_rationale": grade.rationale,
    }
    if grade.binary_score == "no":
        updates["retry_count"] = state.get("retry_count", 0) + 1
    return updates


def should_continue(state: AgentState) -> str:
    if state.get("retry_count", 0) >= _max_retries:
        return "end"
    if state.get("is_verified") == "yes":
        return "end"
    return "rewrite_query"


def build_graph(retriever, config: AppConfig | None = None):
    """Compile retrieve -> generate -> grade with conditional retry loop."""
    global _retriever, _research_chain, _grader_llm, _rewrite_chain, _max_retries

    cfg = config or get_config()
    _max_retries = cfg.agent.max_retries
    _retriever = retriever
    _research_chain, _grader_llm, _rewrite_chain = build_chains(cfg)

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("grade_generation_node", grade_generation_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "grade_generation_node")
    graph.add_conditional_edges(
        "grade_generation_node",
        should_continue,
        {"end": END, "rewrite_query": "retrieve"},
    )
    return graph.compile()
