from __future__ import annotations

import argparse
import os
import sys

from src.orchestrator import main as orchestrator_main
from src.ui import build_app


def _run_ui(host: str, port: int):
    app = build_app()
    app.launch(server_name=host, server_port=port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Autonomous Energy & Ops Investigator entrypoint",
    )
    sub = parser.add_subparsers(dest="cmd", required=False)

    # Default = UI (no subcommand)
    ui_p = sub.add_parser("ui", help="Launch Gradio UI")
    ui_p.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    ui_p.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))

    run_p = sub.add_parser("run", help="Run orchestrator via CLI question")
    run_p.add_argument("question", nargs="*", help="Question string")

    args = parser.parse_args(argv)

    # If no command is provided, run UI by default
    if args.cmd in (None, "ui"):
        host = getattr(args, "host", os.getenv("HOST", "127.0.0.1"))
        port = getattr(args, "port", int(os.getenv("PORT", "7860")))
        _run_ui(host, port)
        return 0

    if args.cmd == "run":
        q = " ".join(args.question).strip()
        if q:
            # mimic `python -m src.orchestrator "..."` by setting argv for orchestrator.main()
            sys.argv = ["-m", "src.orchestrator", q]
        else:
            sys.argv = ["-m", "src.orchestrator"]
        orchestrator_main()
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
