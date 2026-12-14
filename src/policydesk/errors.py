"""Typed domain exceptions mapped once to HTTP responses at the API edge."""


class PolicyDeskError(Exception):
    """Base error for domain failures with safe client-facing messages."""


class NotFoundError(PolicyDeskError):
    """Requested document or resource does not exist."""


class ValidationError(PolicyDeskError):
    """Input or uploaded document failed validation."""


class PermissionDeniedError(PolicyDeskError):
    """Missing, invalid, or revoked API key."""


class ConflictError(PolicyDeskError):
    """Resource conflict (e.g. API key already registered under another name)."""


class ProviderError(PolicyDeskError):
    """Upstream LLM or embedding provider failed after retries."""

    request_id: str | None = None
