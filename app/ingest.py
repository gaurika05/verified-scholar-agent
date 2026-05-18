"""Document ingestion and per-project Chroma collections."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import AppConfig, SourceConfig, collection_name, get_config, openai_api_key


def _load_source(source: SourceConfig):
    path = source.path.strip()
    if source.type == "url" or path.lower().startswith(("http://", "https://")):
        return WebBaseLoader(path).load()
    file_path = Path(path)
    if not file_path.is_absolute():
        from app.config import ROOT_DIR

        file_path = ROOT_DIR / file_path
    return PyPDFLoader(str(file_path)).load()


def get_embeddings():
    return OpenAIEmbeddings(api_key=openai_api_key())


def get_vector_store(
    project_id: str,
    config: AppConfig | None = None,
) -> Chroma:
    """Open an existing Chroma collection for a project."""
    cfg = config or get_config()
    return Chroma(
        persist_directory=str(cfg.persist_path()),
        collection_name=collection_name(project_id),
        embedding_function=get_embeddings(),
    )


def ingest_sources(
    project_id: str,
    sources: list[SourceConfig] | None = None,
    config: AppConfig | None = None,
) -> Chroma:
    """Load, chunk, embed, and store sources for a project collection."""
    cfg = config or get_config()
    source_list = sources if sources is not None else cfg.sources
    if not source_list:
        raise ValueError("No sources provided. Add sources in config.yaml or pass them explicitly.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
    )

    all_chunks = []
    for source in source_list:
        docs = _load_source(source)
        all_chunks.extend(splitter.split_documents(docs))

    if not all_chunks:
        raise ValueError("No document chunks produced from sources.")

    cfg.persist_path().mkdir(parents=True, exist_ok=True)

    return Chroma.from_documents(
        documents=all_chunks,
        embedding=get_embeddings(),
        persist_directory=str(cfg.persist_path()),
        collection_name=collection_name(project_id),
    )


def ingest_single(
    project_id: str,
    path: str,
    source_type: str = "auto",
    config: AppConfig | None = None,
) -> Chroma:
    """Ingest one URL or PDF path into a project collection."""
    path = path.strip()
    if source_type == "auto":
        stype: Literal["url", "pdf"] = (
            "url" if path.lower().startswith(("http://", "https://")) else "pdf"
        )
    else:
        stype = source_type  # type: ignore[assignment]
    return ingest_sources(
        project_id,
        sources=[SourceConfig(type=stype, path=path)],
        config=config,
    )


def list_projects(config: AppConfig | None = None) -> list[str]:
    """List scholar_* collection names in the Chroma persist directory."""
    import chromadb

    cfg = config or get_config()
    persist = cfg.persist_path()
    if not persist.exists():
        return []

    client = chromadb.PersistentClient(path=str(persist))
    return sorted(
        c.name for c in client.list_collections() if c.name.startswith("scholar_")
    )
