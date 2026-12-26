"""Command line: python -m study_agent [question]"""

import argparse
import os
from pathlib import Path

from .agent import Agent
from .models import ChatModel, DemoModel, ModelError
from .planner import Planner
from .search import NoteIndex
from .tools import build_toolbox


def main() -> None:
    parser = argparse.ArgumentParser(prog="study_agent")
    parser.add_argument("question", nargs="*", help="leave empty for an interactive chat")
    parser.add_argument("--notes", type=Path, default=Path("notes"))
    parser.add_argument("--db", default="study.db")
    parser.add_argument("--verbose", action="store_true", help="show each tool call")
    args = parser.parse_args()

    url = os.getenv("LLM_URL")
    if url:
        model = ChatModel(url, os.getenv("LLM_MODEL", "llama3.1"), os.getenv("LLM_API_KEY", ""))
    else:
        model = DemoModel()
        print("(demo mode: rules, not an LLM. Set LLM_URL to use a real model.)")

    planner = Planner(args.db)
    toolbox = build_toolbox(NoteIndex.from_folder(args.notes), planner)
    log = (lambda line: print("  tool:", line)) if args.verbose else (lambda line: None)
    agent = Agent(model, toolbox, on_step=log)

    try:
        if args.question:
            print(agent.ask(" ".join(args.question)))
            return
        while question := input("you> ").strip():
            print(agent.ask(question))
    except ModelError as error:
        raise SystemExit(f"Error: {error}") from error
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        planner.close()


if __name__ == "__main__":
    main()
