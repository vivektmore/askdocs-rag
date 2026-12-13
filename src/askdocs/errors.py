"""Typed domain exceptions mapped once to HTTP responses at the API edge."""


class AskDocsError(Exception):
    """Base error for domain failures with safe client-facing messages."""


class NotFoundError(AskDocsError):
    """Requested document or resource does not exist."""


class ValidationError(AskDocsError):
    """Input or uploaded document failed validation."""


class PermissionDeniedError(AskDocsError):
    """Missing, invalid, or revoked API key."""


class ConflictError(AskDocsError):
    """Resource conflict (e.g. API key already registered under another name)."""


class ProviderError(AskDocsError):
    """Upstream LLM or embedding provider failed after retries."""

    request_id: str | None = None
