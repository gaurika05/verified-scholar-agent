"""CLI: python -m app ingest | python -m app chat \"your question\""""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from app.agent import build_agent, run_chat
from app.config import collection_name, get_config, load_config
from app.ingest import ingest_single, ingest_sources

load_dotenv()


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = load_config()
    project_id = args.project or cfg.default_project

    if args.source:
        print(f"Ingesting into project '{project_id}' ({collection_name(project_id)}): {args.source}")
        ingest_single(project_id, args.source)
    else:
        print(f"Ingesting config sources into project '{project_id}' ({collection_name(project_id)})")
        ingest_sources(project_id, config=cfg)

    print("Done.")


def cmd_chat(args: argparse.Namespace) -> None:
    cfg = load_config()
    project_id = args.project or cfg.default_project
    question = " ".join(args.question)

    print(f"Project: {project_id} | Collection: {collection_name(project_id)}")
    print(f"Question: {question}\n")

    app = build_agent(project_id, cfg, skip_ingest=True)
    result = run_chat(question, project_id, cfg, app=app)

    print(f"Verified: {result['is_verified']}")
    print(f"Rationale: {result.get('grade_rationale', '')}")
    print(f"Retries: {result.get('retry_count', 0)}")
    print(f"\nAnswer:\n{result['messages'][-1].content}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verified Scholar Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Ingest documents into a project collection")
    ingest_p.add_argument("--project", "-p", help="Project / notebook id (default from config)")
    ingest_p.add_argument("--source", "-s", help="Single URL or PDF path to ingest")
    ingest_p.set_defaults(func=cmd_ingest)

    chat_p = sub.add_parser("chat", help="Ask a question against a project collection")
    chat_p.add_argument("question", nargs="+", help="Question text")
    chat_p.add_argument("--project", "-p", help="Project / notebook id (default from config)")
    chat_p.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    try:
        args.func(args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Run: python -m app ingest", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
