"""FastAPI application: grounded Q&A, document ingestion, health check, and lightweight UI."""

import logging
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from askdocs.auth import RateLimiter, parse_bearer, verify_api_key
from askdocs.config import Settings
from askdocs.db import Engines
from askdocs.errors import (
    AskDocsError,
    ConflictError,
    NotFoundError,
    PermissionDeniedError,
    ProviderError,
    ValidationError,
)
from askdocs.ingest import (
    delete_document,
    extract_pdf_text,
    extract_title,
    ingest_document,
    list_documents,
)
from askdocs.models import (
    AskRequest,
    AskResponse,
    DocumentListResponse,
    IngestRequest,
    IngestResult,
)
from askdocs.providers import Embedder, LLMProvider, build_providers
from askdocs.rag import answer_question
from askdocs.tracing import Tracer

logger = logging.getLogger("askdocs.api")
_STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _status_for(exc: AskDocsError) -> int:
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, ValidationError):
        return 422
    if isinstance(exc, PermissionDeniedError):
        return 401
    if isinstance(exc, ConflictError):
        return 409
    if isinstance(exc, ProviderError):
        return 503
    return 500


def build_app(
    settings: Settings,
    engines: Engines,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    limiter: RateLimiter | None = None,
    tracer: Tracer | None = None,
) -> FastAPI:
    """Create the FastAPI app with explicit dependencies (no globals)."""
    default_embedder, default_llm = build_providers(settings)
    active_embedder = embedder or default_embedder
    active_llm = llm or default_llm
    active_limiter = limiter or RateLimiter(settings.rate_limit_per_minute)
    active_tracer = tracer or Tracer(settings)

    app = FastAPI(title="AskDocs RAG — Swanvik Property Management", version="0.1.0")

    @app.exception_handler(AskDocsError)
    async def _domain_error_handler(_: Request, exc: AskDocsError) -> JSONResponse:
        status = _status_for(exc)
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        return JSONResponse({"error": str(exc)}, status_code=status, headers=headers)

    @app.exception_handler(Exception)
    async def _unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
        req_id = uuid.uuid4().hex
        logger.exception("unhandled API error", extra={"fields": {"request_id": req_id}})
        return JSONResponse(
            {"error": f"internal error (request {req_id})"},
            status_code=500,
        )

    def _require_key(authorization: str | None) -> str:
        token = parse_bearer(authorization)
        if token is None:
            raise PermissionDeniedError("missing or invalid API key")
        with Session(engines.read) as session:
            actor = verify_api_key(session, token)
        if actor is None:
            raise PermissionDeniedError("missing or invalid API key")
        return actor

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_STATIC_HTML.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> JSONResponse:
        try:
            with engines.read.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            logger.warning("health check failed", extra={"fields": {"error": type(exc).__name__}})
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ok", "provider": active_llm.name})

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request, response: Response) -> AskResponse | JSONResponse:
        client_ip = request.client.host if request.client else "unknown"
        now_mono = time.monotonic()
        if not active_limiter.allow(client_ip, now_mono):
            retry_after = str(active_limiter.retry_after(client_ip, now_mono))
            return JSONResponse(
                {"error": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": retry_after},
            )
        with Session(engines.read) as session, session.begin():
            result = answer_question(
                session,
                question=body.question,
                strategy=body.strategy,
                settings=settings,
                embedder=active_embedder,
                llm=active_llm,
                tracer=active_tracer,
                now=datetime.now(UTC),
            )
        response.headers["X-Request-ID"] = result.request_id
        return result

    @app.get("/documents", response_model=DocumentListResponse)
    def get_documents() -> DocumentListResponse:
        with Session(engines.read) as session:
            return DocumentListResponse(documents=list_documents(session))

    @app.post("/documents", response_model=IngestResult)
    def post_document_json(
        body: IngestRequest,
        authorization: str | None = Header(default=None),
    ) -> IngestResult:
        _require_key(authorization)
        with Session(engines.write) as session, session.begin():
            return ingest_document(
                session,
                active_embedder,
                source_id=body.source_id,
                title=body.title,
                content=body.content,
                content_type="text/markdown",
                now=datetime.now(UTC),
            )

    @app.post("/documents/upload", response_model=IngestResult)
    async def upload_document(
        source_id: str = Form(...),
        title: str | None = Form(default=None),
        file: UploadFile = File(...),  # noqa: B008
        authorization: str | None = Header(default=None),
    ) -> IngestResult:
        _require_key(authorization)
        if not _SLUG_RE.match(source_id):
            raise ValidationError("source_id must match ^[a-z0-9][a-z0-9_-]*$")
        raw = await file.read()
        if len(raw) > settings.max_upload_bytes:
            raise ValidationError(f"file exceeds {settings.max_upload_bytes} byte limit")
        filename = (file.filename or "").lower()
        if filename.endswith(".pdf") or file.content_type == "application/pdf":
            text_content = extract_pdf_text(raw)
            content_type = "application/pdf"
        else:
            try:
                text_content = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValidationError("text upload must be valid UTF-8") from exc
            content_type = "text/markdown"
        resolved_title = (title or "").strip() or extract_title(text_content, fallback=source_id)
        with Session(engines.write) as session, session.begin():
            return ingest_document(
                session,
                active_embedder,
                source_id=source_id,
                title=resolved_title,
                content=text_content,
                content_type=content_type,
                now=datetime.now(UTC),
            )

    @app.delete("/documents/{source_id}", status_code=204)
    def remove_document(
        source_id: str,
        authorization: str | None = Header(default=None),
    ) -> Response:
        _require_key(authorization)
        with Session(engines.write) as session, session.begin():
            delete_document(session, source_id)
        return Response(status_code=204)

    return app
