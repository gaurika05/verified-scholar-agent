"""Verified Scholar Agent application package."""

from app.agent import build_agent, run_chat
from app.config import AppConfig, get_config, load_config
from app.ingest import get_vector_store, ingest_sources, list_projects

__all__ = [
    "AppConfig",
    "build_agent",
    "get_config",
    "get_vector_store",
    "ingest_sources",
    "list_projects",
    "load_config",
    "run_chat",
]
