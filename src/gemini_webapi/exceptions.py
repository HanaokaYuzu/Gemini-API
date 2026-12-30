from datetime import UTC
from typing import Any


class AuthError(Exception):
    """Exception for authentication errors caused by invalid credentials/cookies."""


class APIError(Exception):
    """Exception for package-level errors which need to be fixed in the future development (e.g. validation errors)."""

    def __init__(
        self,
        message: str = "",
        status_code: int | None = None,
        response: Any = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response
        self.retryable = retryable


class ImageGenerationError(APIError):
    """Exception for generated image parsing errors."""


class GeminiError(Exception):
    """Exception for errors returned from Gemini server which are not handled by the package."""


class TimeoutError(GeminiError):
    """Exception for request timeouts."""


class UsageLimitExceededError(GeminiError):
    """Exception for model usage limit exceeded errors.

    Attributes
    ----------
    message: `str`
        The server-provided error message.
    code: `int | str | None`
        The numeric BardErrorInfo code (e.g. 1030, 1037, 1056) or its enum name.
    reset_time: `datetime | str | None`
        When the quota / usage window recovers, as an aware datetime (UTC) or a
        raw server timestamp string when parsing was not possible.
    """

    def __init__(
        self,
        message: str = "",
        *,
        code: int | str | None = None,
        reset_time: Any = None,
    ) -> None:
        self.message = message
        self.code = code
        self.reset_time = reset_time
        recovery = format_recovery_time(reset_time)
        text = message or "Usage limit exceeded."
        if recovery and recovery not in text:
            text = f"{text} (resets at {recovery})"
        super().__init__(text)

    @property
    def recovery_time(self) -> Any:
        """Alias for :attr:`reset_time` used by callers that log recovery details."""
        return self.reset_time


def format_recovery_time(value: Any) -> str | None:
    """Format a reset timestamp in local time and UTC for logs/exceptions."""
    if value is None:
        return None
    if hasattr(value, "astimezone") and hasattr(value, "isoformat"):
        local = value.astimezone()
        utc = value.astimezone(UTC)
        return f"{local.strftime('%Y-%m-%d %H:%M:%S %Z')} ({utc.strftime('%Y-%m-%d %H:%M:%S UTC')})"
    return str(value)


class ModelInvalidError(GeminiError):
    """Exception for invalid model header string errors."""


class TemporarilyBlockedError(GeminiError):
    """Exception for 429 Too Many Requests when IP is temporarily blocked."""
