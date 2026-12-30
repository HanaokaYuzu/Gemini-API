"""Shared cookie jar state for clients using the same signed-in cookie identity.

Google's web client keeps one cookie jar per browser profile: every tab reads and
writes the same cookies, including the per-request ``*CC`` cookies and the rotated
``__Secure-1PSIDTS`` cookies.  Multiple :class:`GeminiClient` instances that use
the same base cookie identity therefore share one jar here as well, while each
client keeps its own account-scoped state (``authuser``, tokens, session id...).
"""

from __future__ import annotations

import contextlib
import hashlib
import queue
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from http.cookiejar import Cookie, CookieJar
from io import BytesIO
from typing import Any

from curl_cffi import Curl
from curl_cffi.requests import AsyncSession, Cookies


class _ThreadSafeCookieJar(CookieJar):
    """CookieJar whose iteration/clear use the jar's re-entrant cookie lock."""

    _cookies_lock: Any

    def __iter__(self):
        lock: Any = self._cookies_lock
        with lock:
            return iter(list(super().__iter__()))

    def clear(self, domain=None, path=None, name=None):
        lock: Any = self._cookies_lock
        with lock:
            return super().clear(domain, path, name)


def _new_shared_jar() -> Cookies:
    jar = Cookies()
    jar.jar = _ThreadSafeCookieJar()
    return jar


def _jar_lock(jar: Any) -> Any:
    target = getattr(jar, "jar", jar)
    lock = getattr(target, "_cookies_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


def is_volatile_cookie_name(name: str) -> bool:
    """Cookies ending in ``CC`` (SIDCC, *PSIDCC) rotate on every response."""
    return str(name).endswith("CC")


class SharedCookieSession(AsyncSession):
    """AsyncSession bound to a shared jar, matching browser cookie semantics.

    Like browser tabs, requests may overlap: each request snapshots the shared
    jar when sent, and response ``Set-Cookie`` changes are committed atomically
    in response-arrival order.  This wrapper only records which non-volatile
    cookies each response committed for cache freshness/rotation sync.
    """

    def _parse_response(
        self,
        curl: Curl,
        buffer: BytesIO,
        header_buffer: BytesIO,
        default_encoding: str | Callable[[bytes], str],
        discard_cookies: bool,
    ) -> Any:
        # This method commits the transfer's Set-Cookie changes synchronously;
        # diffing immediately around it attributes changes to this response only.
        jar = self.cookies
        with _jar_lock(jar):
            before = _cookie_state_snapshot(jar)
            before_values = {key[0]: str(state[0]) for key, state in before.items()}
            try:
                return super()._parse_response(
                    curl, buffer, header_buffer, default_encoding, discard_cookies
                )
            finally:
                if mark_changed_cookies_updated(jar, before):
                    with contextlib.suppress(Exception):
                        _schedule_shared_cache_persist(jar, before_values)


@dataclass
class _SharedEntry:
    jar: Cookies
    refs: int = 0


_SHARED_STORES: dict[str, _SharedEntry] = {}
_REGISTRY_LOCK = threading.RLock()


def _store_key(identity: str) -> str:
    return hashlib.sha256(str(identity).encode("utf-8")).hexdigest()


def peek_shared_cookie_jar(identity: str) -> Cookies | None:
    """Return the live shared jar for ``identity`` in this process, if any."""
    key = _store_key(identity)
    with _REGISTRY_LOCK:
        entry = _SHARED_STORES.get(key)
        return entry.jar if entry is not None else None


def acquire_shared_cookie_jar(identity: str, seed: Cookies | None = None) -> Cookies:
    """Acquire the shared jar for ``identity``, creating it from ``seed`` if needed."""
    key = _store_key(identity)
    with _REGISTRY_LOCK:
        entry = _SHARED_STORES.get(key)
        if entry is None:
            jar = _new_shared_jar()
            if seed is not None:
                with _jar_lock(seed):
                    for cookie in seed.jar:
                        if cookie.name and not cookie.is_expired():
                            jar.jar.set_cookie(clone_cookie(cookie))
            entry = _SharedEntry(jar=jar, refs=0)
            _SHARED_STORES[key] = entry
        entry.refs += 1
        return entry.jar


def release_shared_cookie_jar(identity: str, jar: Cookies | None = None) -> None:
    """Release one client reference; remove the entry when no client holds it."""
    key = _store_key(identity)
    with _REGISTRY_LOCK:
        entry = _SHARED_STORES.get(key)
        if entry is None or (jar is not None and entry.jar is not jar):
            return
        entry.refs -= 1
        if entry.refs <= 0:
            _SHARED_STORES.pop(key, None)


def bind_session_cookies(session: Any, jar: Cookies) -> None:
    """Point an ``AsyncSession`` (or test double) at a cookie jar.

    ``curl_cffi`` mutates the private ``_cookies`` object from the in-flight
    request, so assigning the public ``cookies`` property (which copies the jar)
    is not enough.  Keeping the public assignment too preserves behavior for
    lightweight test doubles.
    """
    with contextlib.suppress(Exception):
        session.cookies = jar
    with contextlib.suppress(Exception):
        session._cookies = jar


def _cookie_key(cookie: Cookie) -> tuple[str, str, str]:
    domain = str(cookie.domain or "").lstrip(".").lower()
    path = str(cookie.path or "/") or "/"
    return (str(cookie.name), domain, path)


def _storage_cookie_key(cookie: Cookie) -> tuple[str, str, str]:
    """Exact CookieJar key: host-only ``google.com`` != domain ``.google.com``."""
    domain = str(cookie.domain or "").lower()
    path = str(cookie.path or "/") or "/"
    return (str(cookie.name), domain, path)


def _entry_storage_key(entry: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(entry["name"]),
        str(entry.get("domain") or "").lower(),
        str(entry.get("path") or "/"),
    )


def _cookie_map(jar: Cookies) -> dict[tuple[str, str, str], Cookie]:
    with _jar_lock(jar):
        return {_storage_cookie_key(cookie): cookie for cookie in jar.jar if cookie.name}


def clone_cookie(cookie: Cookie) -> Cookie:
    """Deep-copy a cookie, including its HttpOnly ``_rest`` attributes."""
    rest = getattr(cookie, "_rest", None)
    if rest is None:
        rest = getattr(cookie, "rest", None)
    return Cookie(
        version=int(getattr(cookie, "version", 0) or 0),
        name=str(cookie.name),
        value=str(cookie.value),
        port=getattr(cookie, "port", None),
        port_specified=bool(getattr(cookie, "port_specified", False)),
        domain=str(getattr(cookie, "domain", "") or ""),
        domain_specified=bool(getattr(cookie, "domain_specified", False)),
        domain_initial_dot=bool(getattr(cookie, "domain_initial_dot", False)),
        path=str(getattr(cookie, "path", "/") or "/"),
        path_specified=bool(getattr(cookie, "path_specified", False)),
        secure=bool(getattr(cookie, "secure", False)),
        expires=getattr(cookie, "expires", None),
        discard=bool(getattr(cookie, "discard", True)),
        comment=getattr(cookie, "comment", None),
        comment_url=getattr(cookie, "comment_url", None),
        rest=dict(rest or {}),
        rfc2109=bool(getattr(cookie, "rfc2109", False)),
    )


def clone_cookies(jar: Cookies, *, drop_expired: bool = False) -> Cookies:
    """Return a cookie jar with independent Cookie objects."""
    cloned = _new_shared_jar()
    with _jar_lock(jar):
        for cookie in jar.jar:
            if not cookie.name:
                continue
            if drop_expired and cookie.is_expired():
                continue
            cloned.jar.set_cookie(clone_cookie(cookie))
        updated = jar.__dict__.get("_gemini_cookie_updated_at")
        if isinstance(updated, dict):
            cloned.__dict__["_gemini_cookie_updated_at"] = dict(updated)
    return cloned


def _same_cookie_state(left: Cookie, right: Cookie) -> bool:
    return (
        str(left.value) == str(right.value)
        and left.expires == right.expires
        and bool(left.discard) == bool(right.discard)
        and bool(left.secure) == bool(right.secure)
        and str(getattr(left, "domain", "")) == str(getattr(right, "domain", ""))
        and bool(getattr(left, "domain_specified", False))
        == bool(getattr(right, "domain_specified", False))
        and bool(getattr(left, "domain_initial_dot", False))
        == bool(getattr(right, "domain_initial_dot", False))
        and str(left.path or "/") == str(right.path or "/")
        and bool(getattr(left, "path_specified", False))
        == bool(getattr(right, "path_specified", False))
        and dict(getattr(left, "_rest", None) or {}) == dict(getattr(right, "_rest", None) or {})
    )


def _replace_cookie(jar: Cookies, cookie: Cookie) -> None:
    key = _storage_cookie_key(cookie)
    with _jar_lock(jar):
        for existing in list(jar.jar):
            if _storage_cookie_key(existing) == key:
                with contextlib.suppress(KeyError):
                    jar.jar.clear(existing.domain, existing.path, existing.name)
                break
        jar.jar.set_cookie(clone_cookie(cookie))


def _remove_cookie_key(jar: Cookies, key: tuple[str, str, str]) -> bool:
    removed = False
    with _jar_lock(jar):
        for existing in list(jar.jar):
            if _storage_cookie_key(existing) == key:
                with contextlib.suppress(KeyError):
                    jar.jar.clear(existing.domain, existing.path, existing.name)
                removed = True
    return removed


def _updated_map(jar: Cookies) -> dict[tuple[str, str, str], float]:
    data = jar.__dict__.get("_gemini_cookie_updated_at")
    if not isinstance(data, dict):
        data = {}
        jar.__dict__["_gemini_cookie_updated_at"] = data
    return data


def mark_cookie_updated(
    jar: Cookies, cookie_or_key: Cookie | tuple[str, str, str], timestamp: float | None = None
) -> None:
    """Record when a specific cookie in this jar was last updated live."""
    key = cookie_or_key if isinstance(cookie_or_key, tuple) else _cookie_key(cookie_or_key)
    with _jar_lock(jar):
        _updated_map(jar)[key] = time.time() if timestamp is None else timestamp


def mark_auth_cookies_updated(
    jar: Cookies, timestamp: float | None = None, *, only_unmarked: bool = False
) -> None:
    """Record a live update for all non-volatile cookies currently in the jar."""
    ts = time.time() if timestamp is None else timestamp
    with _jar_lock(jar):
        for cookie in jar.jar:
            if not cookie.name or is_volatile_cookie_name(cookie.name):
                continue
            if only_unmarked and cookie_updated_at(jar, _cookie_key(cookie)) > 0:
                continue
            mark_cookie_updated(jar, cookie, ts)


def _cookie_state_snapshot(jar: Cookies) -> dict[tuple[str, str, str], tuple[Any, ...]]:
    state: dict[tuple[str, str, str], tuple[Any, ...]] = {}
    with _jar_lock(jar):
        for cookie in jar.jar:
            if not cookie.name:
                continue
            state[_cookie_key(cookie)] = (
                str(cookie.value),
                cookie.expires,
                bool(cookie.discard),
                bool(cookie.secure),
                str(getattr(cookie, "domain", "")),
                bool(getattr(cookie, "domain_specified", False)),
                bool(getattr(cookie, "domain_initial_dot", False)),
                str(cookie.path or "/"),
                bool(getattr(cookie, "path_specified", False)),
                dict(getattr(cookie, "_rest", None) or {}),
            )
    return state


def mark_changed_cookies_updated(
    jar: Cookies, before: dict[tuple[str, str, str], tuple[Any, ...]]
) -> bool:
    """Mark non-volatile cookies changed by one response and report if any changed."""
    changed_nonvolatile = False
    with _jar_lock(jar):
        after = _cookie_state_snapshot(jar)
        ts = time.time()
        for key, state in after.items():
            if before.get(key) != state and not is_volatile_cookie_name(key[0]):
                mark_cookie_updated(jar, key, ts)
                changed_nonvolatile = True
        updated = _updated_map(jar)
        for key in before:
            if key not in after:
                updated.pop(key, None)
                if not is_volatile_cookie_name(key[0]):
                    changed_nonvolatile = True
    return changed_nonvolatile


_PERSIST_QUEUE: queue.Queue[tuple[Cookies, str, dict[str, str]]] = queue.Queue()
_PERSIST_THREAD: threading.Thread | None = None
_PERSIST_THREAD_LOCK = threading.Lock()


def _persist_worker() -> None:
    while True:
        snapshot, cache_identity, previous = _PERSIST_QUEUE.get()
        try:
            with contextlib.suppress(Exception):
                from .rotate_1psidts import save_cookies

                save_cookies(
                    snapshot,
                    cache_key=cache_identity,
                    previous=previous,
                )
        finally:
            _PERSIST_QUEUE.task_done()


def _ensure_persist_thread() -> None:
    global _PERSIST_THREAD
    if _PERSIST_THREAD is not None and _PERSIST_THREAD.is_alive():
        return
    with _PERSIST_THREAD_LOCK:
        if _PERSIST_THREAD is not None and _PERSIST_THREAD.is_alive():
            return
        thread = threading.Thread(
            target=_persist_worker,
            name="gemini-cookie-cache-persist",
            daemon=True,
        )
        _PERSIST_THREAD = thread
        thread.start()


def wait_shared_cache_persist() -> None:
    """Wait until all queued browser-like cache write-through jobs are flushed."""
    _PERSIST_QUEUE.join()


def _schedule_shared_cache_persist(jar: Cookies, previous: dict[str, str] | None = None) -> None:
    """Persist non-volatile response cookies promptly and in commit order."""
    cache_identity = jar.__dict__.get("_gemini_cache_identity")
    if not isinstance(cache_identity, str) or not cache_identity:
        return
    snapshot = clone_cookies(jar)
    if previous is None:
        previous = {str(c.name): str(c.value) for c in snapshot.jar if c.name}
    _ensure_persist_thread()
    _PERSIST_QUEUE.put((snapshot, cache_identity, dict(previous)))


def cookie_updated_at(jar: Cookies, key: tuple[str, str, str]) -> float:
    with _jar_lock(jar):
        value = _updated_map(jar).get(key, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def apply_cached_cookie_entry(jar: Cookies, entry: dict[str, Any]) -> bool:
    """Apply one cache entry while preserving cookie expiry attributes."""
    name = str(entry["name"])
    value = str(entry["value"])
    key = _entry_storage_key(entry)
    expires = entry.get("expires")
    expires_ts = (
        int(expires)
        if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires > 0
        else None
    )
    with _jar_lock(jar):
        current = _cookie_map(jar).get(key)
        if current is not None:
            updated = clone_cookie(current)
            if str(updated.value) == value and updated.expires == expires_ts:
                return False
            updated.value = value
            updated.expires = expires_ts
            updated.discard = expires_ts is None
            _replace_cookie(jar, updated)
            return True

        cookie = Cookie(
            version=0,
            name=name,
            value=value,
            port=None,
            port_specified=False,
            domain=str(entry.get("domain") or ""),
            domain_specified=bool(entry.get("domain")),
            domain_initial_dot=str(entry.get("domain") or "").startswith("."),
            path=str(entry.get("path") or "/"),
            path_specified=True,
            secure=True,
            expires=expires_ts,
            discard=expires_ts is None,
            comment=None,
            comment_url=None,
            rest={"HttpOnly": ""},
            rfc2109=False,
        )
        jar.jar.set_cookie(cookie)
    return True


def should_keep_local_cookie(jar: Cookies, entry: dict[str, Any]) -> bool:
    """Whether a locally-maintained cookie is newer than a cache entry."""
    key = _entry_storage_key(entry)
    with _jar_lock(jar):
        local = _cookie_map(jar).get(key)
        if local is None or local.is_expired():
            return False
        updated_at = cookie_updated_at(jar, _cookie_key(local))
    if updated_at <= 0:
        return False
    cached_updated = entry.get("updated_at")
    cached_updated_ts = (
        float(cached_updated)
        if isinstance(cached_updated, (int, float)) and not isinstance(cached_updated, bool)
        else 0.0
    )
    return updated_at >= cached_updated_ts


def merge_session_cookies(
    shared_jar: Cookies,
    session_jar: Cookies,
    base_jar: Cookies,
    *,
    allowed_names: Iterable[str] | None = None,
) -> bool:
    """Merge cookies changed during an auth request into the shared jar.

    Only cookies whose value/attributes changed relative to ``base_jar`` are
    considered.  If the shared jar was already updated by another client while
    the request was in flight, that newer value is preserved instead of being
    overwritten by this session's stale snapshot.
    """
    names = set(allowed_names) if allowed_names is not None else None
    with _jar_lock(shared_jar):
        base = _cookie_map(base_jar)
        session = _cookie_map(session_jar)
        current = _cookie_map(shared_jar)
        changed = False
        changed_auth_keys: set[tuple[str, str, str]] = set()

        base_psid = next(
            (str(cookie.value) for cookie in base.values() if cookie.name == "__Secure-1PSID"),
            None,
        )
        session_psid = next(
            (str(cookie.value) for cookie in session.values() if cookie.name == "__Secure-1PSID"),
            None,
        )
        if base_psid is not None and session_psid is None:
            # The auth attempt fell back to a different/guest session without an
            # authenticated PSID; never let it overwrite the shared signed-in jar.
            return False

        for key, cookie in session.items():
            if names is not None and key[0] not in names:
                continue
            base_cookie = base.get(key)
            if base_cookie is not None and _same_cookie_state(base_cookie, cookie):
                continue

            existing = current.get(key)
            if existing is not None:
                if base_cookie is None:
                    if str(existing.value) != str(cookie.value):
                        continue
                elif str(existing.value) != str(base_cookie.value):
                    continue

            _replace_cookie(shared_jar, cookie)
            current[key] = clone_cookie(cookie)
            changed = True
            if not is_volatile_cookie_name(cookie.name):
                changed_auth_keys.add(_cookie_key(cookie))

        for key, base_cookie in base.items():
            if names is not None and key[0] not in names:
                continue
            if key in session:
                continue
            existing = current.get(key)
            if (
                existing is not None
                and str(existing.value) == str(base_cookie.value)
                and _remove_cookie_key(shared_jar, key)
            ):
                current.pop(key, None)
                _updated_map(shared_jar).pop(_cookie_key(base_cookie), None)
                changed = True

        if changed_auth_keys:
            ts = time.time()
            for meta_key in changed_auth_keys:
                mark_cookie_updated(shared_jar, meta_key, ts)
        return changed
