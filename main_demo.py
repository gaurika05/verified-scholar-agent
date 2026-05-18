import argparse
import operator
import os
from typing import Annotated, Literal, TypedDict

from langchain_core.tools import create_retriever_tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class GradeAnswer(BaseModel):
    """Structured grader output for groundedness checks."""

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the answer is fully grounded in the retrieved documents."
    )
    rationale: str = Field(
        description="Brief explanation of the grading decision."
    )


class AgentState(TypedDict):
    """LangGraph state for a verified scholar workflow."""

    messages: Annotated[list[BaseMessage], operator.add]
    documents: list[str]
    is_verified: str
    grade_rationale: str
    retry_count: int


MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Ingestion helpers
# ---------------------------------------------------------------------------


def ingest_document(file_path: str) -> Chroma:
    """Load, split, embed, and store documents in a local Chroma DB."""
    if file_path.lower().startswith(("http://", "https://")):
        loader = WebBaseLoader(file_path)
    else:
        loader = PyPDFLoader(file_path)

    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="verified_scholar_docs",
    )
    return vector_store


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# LCEL research chain (prompt -> llm -> string)
# ---------------------------------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """You are a careful research assistant.
Answer the question ONLY using the provided context.
If the answer is not in the context, say: "I don't know based on the provided context."

Context:
{context}

Question:
{question}
"""
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
)

research_chain = prompt | llm | StrOutputParser()

grader_prompt = ChatPromptTemplate.from_template(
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

grader_llm = llm.with_structured_output(GradeAnswer)

rewrite_prompt = ChatPromptTemplate.from_template(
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

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

# Module-level retriever; set once during startup via build_graph().
_retriever = None


def _last_human_content(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content
    return messages[-1].content


def retrieve_node(state: AgentState) -> dict:
    """Pull the latest question from messages, retrieve matching chunks."""
    question = _last_human_content(state["messages"])

    if state.get("is_verified") == "no" and state.get("grade_rationale"):
        question = rewrite_chain.invoke(
            {"question": question, "rationale": state["grade_rationale"]}
        )
        updates: dict = {"messages": [HumanMessage(content=question)]}
    else:
        updates = {}

    retrieved_docs = _retriever.invoke(question)
    updates["documents"] = [doc.page_content for doc in retrieved_docs]
    return updates


def generate_node(state: AgentState) -> dict:
    """Join retrieved docs into context, run research_chain, append answer."""
    if os.getenv("FORCE_BAD_ANSWER") == "1" and state.get("retry_count", 0) == 0:
        bad_answer = (
            "LangGraph was invented in 1842 by Napoleon and is primarily used "
            "for blockchain pizza delivery networks."
        )
        return {"messages": [AIMessage(content=bad_answer)]}

    context = "\n\n".join(state["documents"])
    question = _last_human_content(state["messages"])

    answer = research_chain.invoke({"context": context, "question": question})
    return {"messages": [AIMessage(content=answer)]}


def grade_generation_node(state: AgentState) -> dict:
    """Grade the latest answer against retrieved documents."""
    answer = state["messages"][-1].content
    documents = "\n\n".join(state["documents"])

    grade = grader_llm.invoke(
        grader_prompt.format_messages(documents=documents, answer=answer)
    )

    updates: dict = {
        "is_verified": grade.binary_score,
        "grade_rationale": grade.rationale,
    }
    if grade.binary_score == "no":
        updates["retry_count"] = state.get("retry_count", 0) + 1
    return updates


def should_continue(state: AgentState) -> str:
    """Route to END when verified or max retries reached; else retry retrieval."""
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "end"
    if state.get("is_verified") == "yes":
        return "end"
    return "rewrite_query"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def build_graph(retriever):
    """Wire retrieve -> generate -> grade with conditional self-correction loop."""
    global _retriever
    _retriever = retriever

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


def _merge_state(state: AgentState, update: dict) -> AgentState:
    merged: AgentState = {
        "messages": list(state.get("messages", [])),
        "documents": list(state.get("documents", [])),
        "is_verified": state.get("is_verified", ""),
        "grade_rationale": state.get("grade_rationale", ""),
        "retry_count": state.get("retry_count", 0),
    }
    for key, value in update.items():
        if key == "messages":
            merged["messages"] = merged["messages"] + value
        else:
            merged[key] = value
    return merged


def run_with_trace(app, initial_state: AgentState) -> AgentState:
    """Stream node updates so you can watch grade/retry routing in real time."""
    print("\n--- Graph execution trace ---")
    running_state = initial_state

    for step in app.stream(initial_state, stream_mode="updates"):
        for node_name, update in step.items():
            print(f"\n▶ Node finished: {node_name}")

            if node_name == "retrieve":
                print(f"  Retrieved {len(update.get('documents', []))} chunks")
                new_msgs = update.get("messages", [])
                if new_msgs:
                    print(f"  Rewritten query: {new_msgs[-1].content[:120]}...")

            if node_name == "generate":
                answer = update.get("messages", [])[-1].content
                print(f"  Answer preview: {answer[:160]}...")

            if node_name == "grade_generation_node":
                preview_state = _merge_state(running_state, update)
                score = update.get("is_verified", "")
                rationale = update.get("grade_rationale", "")
                retries = preview_state.get("retry_count", 0)
                route = should_continue(preview_state)
                print(f"  Grade: {score}")
                print(f"  Rationale: {rationale}")
                print(f"  Retry count: {retries}")
                print(f"  Router decision: {route!r} → {'END' if route == 'end' else 'retrieve (loop)'}")

            running_state = _merge_state(running_state, update)

    print("\n--- Trace complete ---\n")
    return running_state


def load_vector_store(skip_ingest: bool) -> Chroma:
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    if skip_ingest and os.path.isdir("./chroma_db"):
        print("Using existing chroma_db (skip ingest).")
        return Chroma(
            persist_directory="./chroma_db",
            collection_name="verified_scholar_docs",
            embedding_function=embeddings,
        )
    source = "https://blog.langchain.dev/langgraph/"
    print(f"Ingesting: {source}")
    return ingest_document(source)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verified Scholar Agent")
    parser.add_argument(
        "--demo",
        choices=["normal", "off-topic", "force-bad"],
        default="normal",
        help="normal: standard run | off-topic: answer not in docs | force-bad: inject hallucination",
    )
    parser.add_argument("--trace", action="store_true", help="Stream node-by-node execution")
    parser.add_argument("--skip-ingest", action="store_true", help="Reuse existing chroma_db")
    args = parser.parse_args()

    if args.demo == "force-bad":
        os.environ["FORCE_BAD_ANSWER"] = "1"

    questions = {
        "normal": "What is LangGraph used for?",
        "off-topic": "What is the capital of France and who invented it in 1842?",
        "force-bad": "What is LangGraph used for?",
    }
    question = questions[args.demo]

    vector_store = load_vector_store(args.skip_ingest)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    app = build_graph(retriever)

    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "documents": [],
        "is_verified": "",
        "grade_rationale": "",
        "retry_count": 0,
    }

    print(f"Demo mode: {args.demo}")
    print(f"Question: {question}")

    if args.trace:
        result = run_with_trace(app, initial_state)
    else:
        result = app.invoke(initial_state)

    print(f"Verified: {result['is_verified']}")
    print(f"Rationale: {result.get('grade_rationale', '')}")
    print(f"Total retries: {result.get('retry_count', 0)}")
    print(f"Human messages asked: {sum(1 for m in result['messages'] if isinstance(m, HumanMessage))}")
    print(f"\nFinal answer:\n{result['messages'][-1].content}")
