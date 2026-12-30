"""Shared Google cookie authorization helpers."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from gemini_webapi.constants import GEMINI_ORIGIN


def _cookie_value(cookies: Any, name: str) -> str | None:
    jar = getattr(cookies, "jar", cookies)
    return next((cookie.value for cookie in jar if cookie.name == name), None)


def build_sapisidhash_authorization(
    cookies: Any,
    *,
    origin: str = GEMINI_ORIGIN,
    user_identifier: str = "",
) -> str:
    """Build the SAPISIDHASH Authorization header for Google web endpoints."""

    sapisid = _cookie_value(cookies, "SAPISID")
    if not sapisid:
        return ""
    timestamp = int(time.time())

    def digest(value: str) -> str:
        return hashlib.sha1(f"{user_identifier}{timestamp} {value} {origin}".encode()).hexdigest()

    parts = [f"SAPISIDHASH {timestamp}_{digest(sapisid)}_u"]
    for cookie_name, label in (
        ("__Secure-1PAPISID", "SAPISID1PHASH"),
        ("__Secure-3PAPISID", "SAPISID3PHASH"),
    ):
        if value := _cookie_value(cookies, cookie_name):
            parts.append(f"{label} {timestamp}_{digest(value)}_u")
    return " ".join(parts)
