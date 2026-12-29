from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import msgspec
from curl_cffi.requests import Cookies

from .atomic import atomic_write_bytes
from .logger import logger

_NETSCAPE_HTTPONLY_PREFIX = "#HttpOnly_"
_NETSCAPE_HEADER = "# Netscape HTTP Cookie File"


@dataclass(frozen=True)
class _NetscapeEntry:
    domain: str
    include_subdomains: bool
    path: str
    secure: bool
    expires: int
    name: str
    value: str
    http_only: bool


def _is_google_domain(domain: Any) -> bool:
    """Whether a cookie domain belongs to Google (and may be sent to Gemini)."""
    if not isinstance(domain, str) or not domain:
        return False
    normalized = domain.lstrip(".").lower()
    return normalized == "google.com" or normalized.endswith(".google.com")


def _entries_from_objects(items: list[Any]) -> dict[str, str]:
    cookies: dict[str, str] = {}
    now = datetime.now(tz=UTC).timestamp()
    for item in items:
        if not isinstance(item, dict):
            continue
        if "domain" in item and not _is_google_domain(item.get("domain")):
            continue
        expires = item.get("expires")
        if (
            isinstance(expires, (int, float))
            and not isinstance(expires, bool)
            and 0 < expires < now
        ):
            continue
        name = item.get("name")
        value = item.get("value")
        if isinstance(name, str) and name and isinstance(value, str) and value:
            cookies[name] = value
    return cookies


def _parse_cookie_data(data: Any) -> dict[str, str]:
    if isinstance(data, dict):
        if all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            return {k: v for k, v in data.items() if k and v}
        raw_cookies = data.get("cookies")
        if isinstance(raw_cookies, dict) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_cookies.items()
        ):
            return {k: v for k, v in raw_cookies.items() if k and v}
        if isinstance(raw_cookies, list) and (cookies := _entries_from_objects(raw_cookies)):
            return cookies
    elif isinstance(data, list) and (cookies := _entries_from_objects(data)):
        return cookies
    raise ValueError("Unsupported cookie JSON format.")


def load_cookies_file(path: str | Path) -> dict[str, str]:
    """Load cookies from the CLI / extension JSON export formats."""
    try:
        data = msgspec.json.decode(Path(path).read_bytes())
    except (OSError, msgspec.DecodeError) as exc:
        raise ValueError(f"Unable to read cookie JSON file: {path}") from exc
    return _parse_cookie_data(data)


def _parse_netscape_entries(content: str) -> list[_NetscapeEntry]:
    entries: list[_NetscapeEntry] = []
    for line_number, raw_line in enumerate(content.splitlines(), 1):
        line = raw_line.lstrip()
        if not line.strip():
            continue
        http_only = line.startswith(_NETSCAPE_HTTPONLY_PREFIX)
        if http_only:
            line = line.removeprefix(_NETSCAPE_HTTPONLY_PREFIX)
        elif line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) not in (6, 7):
            raise ValueError(
                f"Invalid Netscape cookie line {line_number}: expected 7 tab-separated fields."
            )
        domain, include_subdomains, path, secure, expires, name = fields[:6]
        value = fields[6] if len(fields) == 7 else ""
        if not domain or not name:
            raise ValueError(f"Invalid Netscape cookie line {line_number}: missing domain or name.")
        try:
            expires_at = int(expires)
        except ValueError as exc:
            raise ValueError(
                f"Invalid Netscape cookie line {line_number}: invalid expiry."
            ) from exc
        entries.append(
            _NetscapeEntry(
                domain=domain,
                include_subdomains=include_subdomains.strip().lower() == "true",
                path=path or "/",
                secure=secure.strip().lower() == "true",
                expires=expires_at,
                name=name,
                value=value,
                http_only=http_only,
            )
        )
    return entries


def load_netscape_cookies_file(path: str | Path) -> dict[str, str]:
    """Load cookies from a Netscape cookies.txt export, keeping only Google cookies."""
    try:
        content = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Unable to read Netscape cookie file: {path}") from exc

    now = datetime.now(tz=UTC).timestamp()
    cookies: dict[str, str] = {}
    for entry in _parse_netscape_entries(content):
        if not _is_google_domain(entry.domain):
            continue
        if not entry.name or not entry.value:
            continue
        if 0 < entry.expires < now:
            continue
        cookies[entry.name] = entry.value
    if not cookies:
        raise ValueError(f"No valid Google cookies found in Netscape cookie file: {path}")
    return cookies


def _merge_google_cookie_values(
    original: Mapping[str, str],
    cookies: Cookies,
) -> dict[str, str]:
    merged = dict(original)
    now = datetime.now(tz=UTC).timestamp()
    for cookie in cookies.jar:
        name = getattr(cookie, "name", None)
        value = getattr(cookie, "value", None)
        if not (isinstance(name, str) and name and isinstance(value, str) and value):
            continue
        if not _is_google_domain(getattr(cookie, "domain", None)):
            continue
        expires = getattr(cookie, "expires", None)
        if (
            isinstance(expires, (int, float))
            and not isinstance(expires, bool)
            and 0 < expires < now
        ):
            continue
        if hasattr(cookie, "is_expired") and cookie.is_expired():
            continue
        merged[name] = value
    return merged


def _jar_netscape_entries(cookies: Cookies) -> dict[str, _NetscapeEntry]:
    entries: dict[str, _NetscapeEntry] = {}
    now = datetime.now(tz=UTC).timestamp()
    for cookie in cookies.jar:
        name = getattr(cookie, "name", None)
        value = getattr(cookie, "value", None)
        domain = getattr(cookie, "domain", None)
        if not (isinstance(name, str) and name and isinstance(value, str) and value):
            continue
        if not isinstance(domain, str) or not _is_google_domain(domain):
            continue
        expires = getattr(cookie, "expires", None)
        if (
            isinstance(expires, (int, float))
            and not isinstance(expires, bool)
            and 0 < expires < now
        ):
            continue
        if hasattr(cookie, "is_expired") and cookie.is_expired():
            continue
        expires_at = (
            int(expires)
            if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires > 0
            else 0
        )
        path = getattr(cookie, "path", None)
        entries[name] = _NetscapeEntry(
            domain=domain,
            include_subdomains=domain.startswith("."),
            path=path if isinstance(path, str) and path else "/",
            secure=bool(getattr(cookie, "secure", False)),
            expires=expires_at,
            name=name,
            value=value,
            http_only=False,
        )
    return entries


def _format_netscape_entry(entry: _NetscapeEntry) -> str:
    prefix = _NETSCAPE_HTTPONLY_PREFIX if entry.http_only else ""
    include_subdomains = "TRUE" if entry.include_subdomains else "FALSE"
    secure = "TRUE" if entry.secure else "FALSE"
    return (
        f"{prefix}{entry.domain}\t{include_subdomains}\t{entry.path}\t"
        f"{secure}\t{entry.expires}\t{entry.name}\t{entry.value}"
    )


def save_cookies_file(
    path: str | Path,
    original: Mapping[str, str],
    cookies: Cookies,
    *,
    verbose: bool = False,
) -> list[str]:
    """Persist updated cookie values back to the JSON file, returning changed keys."""
    merged = _merge_google_cookie_values(original, cookies)
    changed = [key for key, value in merged.items() if original.get(key) != value]
    if not changed:
        return []

    payload = {
        "updated_at": datetime.now(tz=UTC).isoformat().replace("+00:00", "Z"),
        "cookies": dict(sorted(merged.items())),
    }
    target = Path(path)
    atomic_write_bytes(target, msgspec.json.encode(payload))
    if verbose:
        logger.debug(f"Persisted cookies ({', '.join(changed)})")
    return changed


def save_netscape_cookies_file(
    path: str | Path,
    original: Mapping[str, str],
    cookies: Cookies,
    *,
    verbose: bool = False,
) -> list[str]:
    """Persist updated cookie values back to a Netscape cookies.txt file."""
    merged = _merge_google_cookie_values(original, cookies)
    changed = [key for key, value in merged.items() if original.get(key) != value]
    if not changed:
        return []

    target = Path(path)
    try:
        original_entries = _parse_netscape_entries(target.read_text(encoding="utf-8-sig"))
    except OSError:
        original_entries = []

    existing_by_name = {
        entry.name: entry for entry in original_entries if _is_google_domain(entry.domain)
    }
    jar_entries = _jar_netscape_entries(cookies)
    ordered_names = list(
        dict.fromkeys(
            entry.name
            for entry in original_entries
            if entry.name in merged and _is_google_domain(entry.domain)
        )
    )
    ordered_names.extend(sorted(name for name in merged if name not in set(ordered_names)))

    lines = [_NETSCAPE_HEADER]
    for name in ordered_names:
        existing = existing_by_name.get(name)
        jar_entry = jar_entries.get(name)
        if jar_entry is not None:
            entry = _NetscapeEntry(
                domain=jar_entry.domain,
                include_subdomains=jar_entry.include_subdomains,
                path=jar_entry.path,
                secure=jar_entry.secure,
                expires=jar_entry.expires,
                name=name,
                value=merged[name],
                http_only=existing.http_only if existing is not None else False,
            )
        elif existing is not None:
            entry = _NetscapeEntry(
                domain=existing.domain,
                include_subdomains=existing.include_subdomains,
                path=existing.path,
                secure=existing.secure,
                expires=existing.expires,
                name=name,
                value=merged[name],
                http_only=existing.http_only,
            )
        else:
            entry = _NetscapeEntry(
                domain=".google.com",
                include_subdomains=True,
                path="/",
                secure=True,
                expires=0,
                name=name,
                value=merged[name],
                http_only=False,
            )
        lines.append(_format_netscape_entry(entry))

    atomic_write_bytes(target, ("\n".join(lines) + "\n").encode("utf-8"))
    if verbose:
        logger.debug(f"Persisted cookies ({', '.join(changed)})")
    return changed
