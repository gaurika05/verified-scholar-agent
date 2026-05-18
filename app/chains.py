"""LCEL chains and LLM instances driven by config."""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import AppConfig, get_config, openai_api_key
from app.state import GradeAnswer

RESEARCH_PROMPT = ChatPromptTemplate.from_template(
    """You are a careful research assistant.
Answer the question ONLY using the provided context.
If the answer is not in the context, say: "I don't know based on the provided context."

Context:
{context}

Question:
{question}
"""
)

GRADER_PROMPT = ChatPromptTemplate.from_template(
    """You are a strict fact-checking grader.
Compare the student's answer against ONLY the retrieved documents below.
Reply with binary_score='yes' only if every factual claim in the answer is
directly supported by the documents. Otherwise reply with binary_score='no'.

Retrieved documents:
{documents}

Student answer:
{answer}
"""
)

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """You improve search queries for a RAG system.
Given the original question and why the last answer failed verification,
write a clearer, more specific question that will retrieve better context.
Return ONLY the rewritten question, no preamble.

Original question:
{question}

Grader feedback:
{rationale}
"""
)


def get_llm(config: AppConfig | None = None) -> ChatOpenAI:
    cfg = config or get_config()
    return ChatOpenAI(
        model=cfg.llm.model,
        api_key=openai_api_key(),
        temperature=cfg.llm.temperature,
    )


def build_chains(config: AppConfig | None = None):
    """Return research, grader, and rewrite runnables."""
    cfg = config or get_config()
    llm = get_llm(cfg)
    research_chain = RESEARCH_PROMPT | llm | StrOutputParser()
    grader_llm = llm.with_structured_output(GradeAnswer)
    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
    return research_chain, grader_llm, rewrite_chain
