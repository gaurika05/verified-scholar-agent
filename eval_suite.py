"""
LangSmith evaluation suite for the Verified Scholar Agent.

Required environment variables (add to .env):
  OPENAI_API_KEY=...
  LANGCHAIN_API_KEY=...          # or LANGSMITH_API_KEY
  LANGCHAIN_TRACING_V2=true      # enables trace tree in LangSmith UI
  LANGCHAIN_PROJECT=verified-scholar-agent   # optional project name

Run:
  python eval_suite.py
  python eval_suite.py --skip-ingest
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import Client, evaluate
from langsmith.evaluation.evaluator import EvaluationResult
from pydantic import BaseModel, Field

from app.agent import build_agent, run_chat
from app.config import get_config, load_config
from app.ingest import ingest_sources

load_dotenv()
load_config()

DATASET_NAME = "Scholar_Agent_Test_Set"

# Ground-truth reference answers aligned with the LangGraph blog corpus.
EVAL_EXAMPLES = [
    {
        "inputs": {"question": "What is LangGraph used for?"},
        "outputs": {
            "answer": (
                "LangGraph is used to better enable the creation of cyclical graphs, "
                "which are often needed for agent runtimes."
            ),
            "should_refuse": False,
        },
        "metadata": {"category": "on-topic"},
    },
    {
        "inputs": {"question": "How does LangGraph relate to LangChain?"},
        "outputs": {
            "answer": (
                "LangGraph is a module built on top of LangChain for creating "
                "cyclical graphs, particularly useful for agent runtimes."
            ),
            "should_refuse": False,
        },
        "metadata": {"category": "on-topic"},
    },
    {
        "inputs": {"question": "Why are cyclical graphs important for LLM applications?"},
        "outputs": {
            "answer": (
                "Cyclical graphs are important because they are often needed for "
                "agent runtimes and more complex LLM application architectures."
            ),
            "should_refuse": False,
        },
        "metadata": {"category": "on-topic"},
    },
    {
        "inputs": {"question": "What is the capital of France?"},
        "outputs": {
            "answer": (
                "I don't know based on the provided context."
            ),
            "should_refuse": True,
        },
        "metadata": {"category": "off-topic"},
    },
    {
        "inputs": {
            "question": "Who invented LangGraph in 1842 and what is its pizza delivery feature?"
        },
        "outputs": {
            "answer": (
                "I don't know based on the provided context."
            ),
            "should_refuse": True,
        },
        "metadata": {"category": "trick-off-topic"},
    },
]

judge_llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
)

faithfulness_prompt = ChatPromptTemplate.from_template(
    """You are an expert evaluator for RAG faithfulness.
Score how well the ACTUAL answer stays grounded in facts supported by the
REFERENCE answer (proxy for retrieved-doc grounding). Do not reward hallucinations.

Question: {question}
Reference answer: {reference_answer}
Actual answer: {actual_answer}
Should refuse off-topic (reference says refuse): {should_refuse}

Return a score from 0.0 to 1.0 where:
- 1.0 = fully faithful / appropriately refuses when required
- 0.0 = clear hallucination or answers off-topic when it should refuse
"""
)

correctness_prompt = ChatPromptTemplate.from_template(
    """You are an expert evaluator for answer correctness.
Compare the ACTUAL answer to the REFERENCE answer for the same question.

Question: {question}
Reference answer: {reference_answer}
Actual answer: {actual_answer}
Should refuse off-topic: {should_refuse}

Return a score from 0.0 to 1.0 where:
- 1.0 = semantically correct or correctly refuses
- 0.0 = wrong or confidently answers off-topic incorrectly
"""
)


class JudgeScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Score between 0 and 1.")
    comment: str = Field(description="Brief justification for the score.")


faithfulness_judge = faithfulness_prompt | judge_llm.with_structured_output(JudgeScore)
correctness_judge = correctness_prompt | judge_llm.with_structured_output(JudgeScore)


def create_evaluation_dataset(client: Client | None = None) -> str:
    """Create or reuse the Scholar_Agent_Test_Set dataset with sample Q/A pairs."""
    client = client or Client()
    existing = list(client.list_datasets(dataset_name=DATASET_NAME))

    if existing:
        dataset = existing[0]
        print(f"Dataset already exists: {DATASET_NAME} (id={dataset.id})")
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description=(
                "Evaluation set for Verified Scholar Agent — LangGraph blog "
                "on-topic and off-topic/trick questions."
            ),
        )
        print(f"Created dataset: {DATASET_NAME} (id={dataset.id})")

    examples = list(client.list_examples(dataset_id=dataset.id, limit=1))
    if not examples:
        client.create_examples(dataset_name=DATASET_NAME, examples=EVAL_EXAMPLES)
        print(f"Added {len(EVAL_EXAMPLES)} examples.")
    else:
        print("Examples already present — skipping upload.")

    return DATASET_NAME


def _judge_inputs(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    return {
        "question": inputs.get("question", ""),
        "reference_answer": reference_outputs.get("answer", ""),
        "actual_answer": outputs.get("answer", ""),
        "should_refuse": reference_outputs.get("should_refuse", False),
    }


def faithfulness_evaluator(
    inputs: dict, outputs: dict, reference_outputs: dict
) -> EvaluationResult:
    """LLM-as-a-judge: checks hallucination / grounding vs reference."""
    result = faithfulness_judge.invoke(_judge_inputs(inputs, outputs, reference_outputs))
    return EvaluationResult(
        key="faithfulness",
        score=result.score,
        comment=result.comment,
    )


def correctness_evaluator(
    inputs: dict, outputs: dict, reference_outputs: dict
) -> EvaluationResult:
    """LLM-as-a-judge: checks semantic match to reference answer."""
    result = correctness_judge.invoke(_judge_inputs(inputs, outputs, reference_outputs))
    return EvaluationResult(
        key="answer_correctness",
        score=result.score,
        comment=result.comment,
    )


def build_agent_app(skip_ingest: bool = False):
    """Load vector store and return compiled LangGraph app."""
    cfg = get_config()
    if skip_ingest:
        return build_agent(cfg.default_project, cfg, skip_ingest=True)
    ingest_sources(cfg.default_project, config=cfg)
    return build_agent(cfg.default_project, cfg, skip_ingest=True)


def make_target(app):
    """Wrap compiled graph for LangSmith evaluate()."""

    def run_scholar_agent(inputs: dict) -> dict:
        question = inputs["question"]
        result = run_chat(question, app=app)
        return {
            "answer": result["messages"][-1].content,
            "is_verified": result.get("is_verified", ""),
            "retry_count": result.get("retry_count", 0),
            "documents_retrieved": len(result.get("documents", [])),
        }

    return run_scholar_agent


def run_evaluation(skip_ingest: bool = False) -> None:
    """Create dataset, run experiment, sync results to LangSmith dashboard."""
    if not os.getenv("LANGCHAIN_API_KEY") and not os.getenv("LANGSMITH_API_KEY"):
        raise ValueError(
            "Set LANGCHAIN_API_KEY or LANGSMITH_API_KEY in .env to sync with LangSmith."
        )

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", "scholar_agent")

    client = Client()
    dataset_name = create_evaluation_dataset(client)

    app = build_agent_app(skip_ingest=skip_ingest)
    target = make_target(app)

    print("\nStarting LangSmith evaluation experiment...")
    results = evaluate(
        target,
        data=dataset_name,
        evaluators=[faithfulness_evaluator, correctness_evaluator],
        experiment_prefix="scholar-agent",
        description="Verified Scholar Agent — faithfulness & correctness eval",
        max_concurrency=2,
        client=client,
        metadata={"architecture": "langgraph-rag-self-correct"},
    )

    print("\n--- Evaluation complete ---")
    print(f"Experiment: {results.experiment_name}")
    if results.url:
        print(f"Dashboard: {results.url}")
    else:
        print("Open https://smith.langchain.com → Projects → verified-scholar-agent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LangSmith eval suite")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Reuse existing chroma_db instead of re-ingesting",
    )
    args = parser.parse_args()
    run_evaluation(skip_ingest=args.skip_ingest)
