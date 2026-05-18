"""Load application settings from config.yaml and environment."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


class LLMSettings(BaseModel):
    model: str = "gpt-4o-mini"
    temperature: float = 0


class RetrievalSettings(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4


class VectorStoreSettings(BaseModel):
    persist_directory: str = "./chroma_db"


class AgentSettings(BaseModel):
    max_retries: int = 2


class SourceConfig(BaseModel):
    type: Literal["url", "pdf"]
    path: str


class AppConfig(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    default_project: str = "default"
    sources: list[SourceConfig] = Field(default_factory=list)

    def persist_path(self) -> Path:
        path = Path(self.vector_store.persist_directory)
        if not path.is_absolute():
            path = ROOT_DIR / path
        return path


_config: AppConfig | None = None


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load and validate config from YAML."""
    global _config
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        _config = AppConfig()
        return _config

    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    _config = AppConfig.model_validate(raw)
    return _config


def get_config() -> AppConfig:
    """Return cached config, loading defaults if needed."""
    global _config
    if _config is None:
        return load_config()
    return _config


def collection_name(project_id: str) -> str:
    """Map a project/notebook id to a unique Chroma collection name."""
    safe = "".join(
        c if c.isalnum() or c in "-_" else "_" for c in project_id.strip()
    )
    return f"scholar_{safe or 'default'}"


def openai_api_key() -> str | None:
    return os.getenv("OPENAI_API_KEY")
