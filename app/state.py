"""LangGraph state and structured grader schema."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class GradeAnswer(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="Whether the answer is fully grounded in the retrieved documents."
    )
    rationale: str = Field(description="Brief explanation of the grading decision.")


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    documents: list[str]
    is_verified: str
    grade_rationale: str
    retry_count: int
