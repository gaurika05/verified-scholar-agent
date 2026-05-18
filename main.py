"""
Backward-compatible entrypoint. Prefer:
  python -m app ingest
  python -m app chat "your question"
  streamlit run ui.py
"""

from dotenv import load_dotenv
from app.agent import build_agent, run_chat
from app.config import get_config, load_config

load_dotenv()
load_config()


if __name__ == "__main__":
    cfg = get_config()
    app = build_agent(cfg.default_project, cfg, skip_ingest=True)

    result = run_chat("What is LangGraph used for?", cfg.default_project, cfg, app=app)

    print(f"Verified: {result['is_verified']}")
    print(f"Rationale: {result.get('grade_rationale', '')}")
    print(result["messages"][-1].content)
