"""Helpers for scoping Gemini web URLs to a signed-in Google account slot."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from gemini_webapi.constants import Endpoint

_ACCOUNT_PATH_RE = re.compile(r"^/u/\d+(?=/|$)")


def _account_prefix(authuser: int) -> str:
    return f"/u/{authuser}" if authuser > 0 else ""


def _strip_account_prefix(path: str) -> str:
    normalized = path if path.startswith("/") else f"/{path}"
    if match := _ACCOUNT_PATH_RE.match(normalized):
        return normalized[match.end() :]
    return normalized


def _scoped_path(path: str, authuser: int) -> str:
    rest = _strip_account_prefix(path)
    prefix = _account_prefix(authuser)
    if not rest:
        return prefix or "/"
    return f"{prefix}{rest}"


def with_authuser(url: str, authuser: int) -> str:
    """Prefix a Gemini web URL path with ``/u/N`` for a non-default account."""
    parsed = urlsplit(url)
    if authuser > 0:
        path = _scoped_path(parsed.path, authuser)
    elif _ACCOUNT_PATH_RE.match(parsed.path if parsed.path.startswith("/") else f"/{parsed.path}"):
        path = _strip_account_prefix(parsed.path) or "/"
    else:
        return url
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            parsed.query,
            parsed.fragment,
        )
    )


def with_authuser_path(path: str, authuser: int) -> str:
    """Scope a Gemini web path (for example ``source-path``) to account ``N``."""
    if authuser > 0:
        return _scoped_path(path, authuser)
    normalized = path if path.startswith("/") else f"/{path}"
    if _ACCOUNT_PATH_RE.match(normalized):
        return _strip_account_prefix(path) or "/"
    return path


def authuser_app_path(authuser: int, suffix: str = "") -> str:
    """Return the account-scoped app page path, with an optional suffix."""
    base = urlsplit(with_authuser(str(Endpoint.INIT), authuser)).path.rstrip("/")
    path = f"{base}/{suffix.lstrip('/')}" if suffix else base
    return with_authuser_path(path, authuser)


def with_authuser_query(url: str, authuser: int) -> str:
    """Set ``authuser=N`` on a Google upload URL, replacing any existing value."""
    parsed = urlsplit(url)
    original = parse_qsl(parsed.query, keep_blank_values=True)
    query = [(key, value) for key, value in original if key != "authuser"]
    if authuser > 0:
        query.append(("authuser", str(authuser)))
    elif len(query) == len(original):
        return url
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
    )


def client_authuser(client_ref: object | None) -> int:
    """Return a valid non-negative account index from a client reference."""
    authuser = getattr(client_ref, "authuser", 0) if client_ref else 0
    if not isinstance(authuser, int) or isinstance(authuser, bool) or authuser < 0:
        return 0
    return authuser


def with_media_query(
    url: str,
    *,
    authuser: int = 0,
    alr: bool = False,
) -> str:
    """Add account and ``alr`` query parameters to a media URL."""
    if authuser <= 0 and not alr:
        return url
    parsed = urlsplit(url)
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key not in {"authuser", "alr"}
    ]
    if authuser > 0:
        query.append(("authuser", str(authuser)))
    if alr:
        query.append(("alr", "yes"))
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
    )
