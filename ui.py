"""
Streamlit UI for Verified Scholar Agent.

Run:
  streamlit run ui.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import build_agent, run_chat
from app.config import collection_name, get_config, load_config
from app.ingest import ingest_single, ingest_sources, list_projects

load_dotenv()
load_config()


def _project_label(collection: str) -> str:
    if collection.startswith("scholar_"):
        return collection.removeprefix("scholar_")
    return collection


def sidebar_project() -> str:
    cfg = get_config()
    existing = [_project_label(c) for c in list_projects()]

    st.sidebar.header("Project / Notebook")
    mode = st.sidebar.radio("Project", ["Existing", "New"], horizontal=True)

    if mode == "New":
        project_id = st.sidebar.text_input(
            "New project id",
            value="my_research",
            help="Letters, numbers, hyphens, underscores only.",
        )
    else:
        options = existing or [cfg.default_project]
        project_id = st.sidebar.selectbox("Select project", options)

    st.sidebar.caption(f"Chroma collection: `{collection_name(project_id)}`")
    return project_id.strip() or cfg.default_project


def page_ingest(project_id: str) -> None:
    st.subheader("Add documents")
    st.caption("Ingest sources into this project's vector collection.")

    tab_url, tab_pdf, tab_config = st.tabs(["URL", "PDF upload", "Config sources"])

    with tab_url:
        url = st.text_input("Document URL", placeholder="https://...")
        if st.button("Ingest URL", key="ingest_url"):
            if not url.strip():
                st.error("Enter a URL.")
            else:
                with st.spinner("Ingesting..."):
                    ingest_single(project_id, url.strip())
                st.success(f"Ingested into project `{project_id}`.")

    with tab_pdf:
        uploaded = st.file_uploader("PDF file", type=["pdf"])
        if st.button("Ingest PDF", key="ingest_pdf") and uploaded:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            try:
                with st.spinner("Ingesting PDF..."):
                    ingest_single(project_id, tmp_path, source_type="pdf")
                st.success(f"Ingested `{uploaded.name}` into project `{project_id}`.")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    with tab_config:
        cfg = get_config()
        st.write("Sources from `config.yaml`:")
        for s in cfg.sources:
            st.write(f"- **{s.type}**: `{s.path}`")
        if st.button("Ingest all config sources", key="ingest_config"):
            with st.spinner("Ingesting..."):
                ingest_sources(project_id)
            st.success("Config sources ingested.")


def page_chat(project_id: str) -> None:
    st.subheader("Chat with verification")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if st.session_state.get("active_project") != project_id:
        st.session_state.messages = []
        st.session_state.active_project = project_id

    for msg in st.session_state.messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(msg.content)
            if isinstance(msg, AIMessage) and msg.additional_kwargs.get("meta"):
                meta = msg.additional_kwargs["meta"]
                badge = "✅ Verified" if meta.get("is_verified") == "yes" else "⚠️ Not verified"
                st.caption(f"{badge} | Retries: {meta.get('retry_count', 0)}")
                if meta.get("grade_rationale"):
                    with st.expander("Grader rationale"):
                        st.write(meta["grade_rationale"])
                if meta.get("documents"):
                    with st.expander("Retrieved chunks"):
                        for i, doc in enumerate(meta["documents"][:4], 1):
                            st.markdown(f"**Chunk {i}**")
                            st.text(doc[:500] + ("..." if len(doc) > 500 else ""))

    question = st.chat_input("Ask a question about your documents...")
    if not question:
        return

    st.session_state.messages.append(HumanMessage(content=question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("retrieve → generate → grade..."):
            try:
                app = build_agent(project_id, skip_ingest=True)
                result = run_chat(question, project_id, app=app)
            except Exception as e:
                st.error(str(e))
                st.info("Ingest documents first (Ingest tab).")
                return

        answer = result["messages"][-1].content
        meta = {
            "is_verified": result.get("is_verified"),
            "grade_rationale": result.get("grade_rationale"),
            "retry_count": result.get("retry_count", 0),
            "documents": result.get("documents", []),
        }
        st.markdown(answer)
        badge = "✅ Verified" if meta["is_verified"] == "yes" else "⚠️ Not verified"
        st.caption(f"{badge} | Retries: {meta['retry_count']}")
        if meta["grade_rationale"]:
            with st.expander("Grader rationale"):
                st.write(meta["grade_rationale"])

        st.session_state.messages.append(
            AIMessage(content=answer, additional_kwargs={"meta": meta})
        )


def main() -> None:
    st.set_page_config(page_title="Verified Scholar", page_icon="📚", layout="wide")
    st.title("Verified Scholar Agent")
    st.caption("RAG + self-correction loop with groundedness grading")

    project_id = sidebar_project()
    page = st.sidebar.radio("Go to", ["Chat", "Ingest"], label_visibility="collapsed")

    if page == "Ingest":
        page_ingest(project_id)
    else:
        page_chat(project_id)


if __name__ == "__main__":
    main()
