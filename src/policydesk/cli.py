"""CLI entry point: serve, bootstrap, ingest, create-key, and eval."""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import uvicorn
from sqlalchemy.orm import Session

from policydesk.api import build_app
from policydesk.auth import create_api_key
from policydesk.bootstrap import run_bootstrap
from policydesk.config import load_settings
from policydesk.db import make_admin_engine, make_engines
from policydesk.eval_runner import (
    evaluate_strategy,
    format_markdown_table,
    load_eval_dataset,
    make_ragas_scorer,
    save_results,
)
from policydesk.ingest import SOURCE_ID_RE, extract_pdf_text, extract_title, ingest_document
from policydesk.models import Strategy
from policydesk.providers import build_providers
from policydesk.tracing import Tracer


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            line.update(fields)
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)


def _parse_strategies(value: str) -> list[Strategy]:
    try:
        return [Strategy(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "strategies must be a comma-separated list of "
            "fixed-vector, section-vector, section-hybrid"
        ) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="policydesk")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="run the FastAPI HTTP server")
    commands.add_parser("bootstrap", help="migrate, create roles, and seed the corpus")

    ingest_cmd = commands.add_parser("ingest", help="ingest a local Markdown or PDF file")
    ingest_cmd.add_argument("path", type=Path)
    ingest_cmd.add_argument("--source-id", default=None)

    key_cmd = commands.add_parser("create-key", help="create an API key (shown once)")
    key_cmd.add_argument("--name", required=True)

    eval_cmd = commands.add_parser("eval", help="run evaluation harness across strategies")
    eval_cmd.add_argument(
        "--strategies",
        type=_parse_strategies,
        default="fixed-vector,section-vector,section-hybrid",
    )
    eval_cmd.add_argument("--dataset", type=Path, default=Path("evals/dataset.json"))
    eval_cmd.add_argument("--out", type=Path, default=Path("evals/latest_results.json"))
    eval_cmd.add_argument("--ragas", action="store_true", help="compute Ragas LLM-judge scores")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    settings = load_settings()
    configure_logging(settings.log_level)
    now = datetime.now(UTC)

    if args.command == "bootstrap":
        run_bootstrap(settings, now)
    elif args.command == "create-key":
        admin = make_admin_engine(settings)
        with Session(admin) as session, session.begin():
            key = create_api_key(session, args.name, now)
        admin.dispose()
        print(key)
    elif args.command == "ingest":
        path: Path = args.path
        if not path.is_file():
            raise SystemExit(f"file not found: {path}")
        source_id = args.source_id or path.stem.lower().replace(" ", "-")
        if not SOURCE_ID_RE.match(source_id):
            raise SystemExit(
                f"invalid source id {source_id!r}: use --source-id with lowercase letters, "
                "digits, '-' or '_' (2-128 characters)"
            )
        if path.suffix.lower() == ".pdf":
            text = extract_pdf_text(path.read_bytes())
            content_type = "application/pdf"
        else:
            text = path.read_text(encoding="utf-8")
            content_type = "text/markdown"
        title = extract_title(text, fallback=source_id)
        embedder, _ = build_providers(settings)
        engines = make_engines(settings)
        with Session(engines.write) as session, session.begin():
            res = ingest_document(
                session,
                embedder,
                source_id=source_id,
                title=title,
                content=text,
                content_type=content_type,
                now=now,
            )
        engines.dispose()
        print(res.model_dump_json())
    elif args.command == "eval":
        dataset = load_eval_dataset(args.dataset)
        embedder, llm = build_providers(settings)
        tracer = Tracer(settings)
        scorer = make_ragas_scorer(settings) if args.ragas else None
        engines = make_engines(settings)
        summaries = []
        with Session(engines.read) as session:
            for strategy in args.strategies:
                summaries.append(
                    evaluate_strategy(
                        session,
                        dataset,
                        strategy=strategy,
                        settings=settings,
                        embedder=embedder,
                        llm=llm,
                        tracer=tracer,
                        ragas_scorer=scorer,
                    )
                )
        engines.dispose()
        save_results(args.out, summaries, now)
        print(format_markdown_table(summaries))
    else:
        uvicorn.run(
            build_app(settings, make_engines(settings)),
            host=settings.host,
            port=settings.port,
            log_config=None,
            # The app reads X-Forwarded-For itself (TRUSTED_PROXY_HOPS); uvicorn must not
            # rewrite the client address first.
            proxy_headers=False,
        )


if __name__ == "__main__":  # pragma: no cover
    main()
