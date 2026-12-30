import asyncio
import contextlib
import hashlib
import json
import os
import random
import re
import stat
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlencode, urlsplit
from weakref import WeakKeyDictionary

import msgspec
from curl_cffi.requests import AsyncSession, Cookies

from gemini_webapi.constants import (
    COOKIE_1PSID,
    COOKIE_1PSIDTS,
    COOKIE_CACHE_EXTENSION,
    COOKIE_CACHE_PREFIX,
    Endpoint,
    Headers,
    format_http_version,
)
from gemini_webapi.exceptions import AuthError

from .atomic import atomic_write_bytes
from .cookie_store import (
    apply_cached_cookie_entry,
    cookie_updated_at,
    is_volatile_cookie_name,
    mark_cookie_updated,
    should_keep_local_cookie,
)
from .logger import logger
from .parsing import extract_json_from_response


def extract_cookie_value(cookies: Cookies, name: str) -> str | None:
    """Extract a cookie value from a curl_cffi Cookies jar."""
    return next((cookie.value for cookie in cookies.jar if cookie.name == name), None)


def _hash_cache_key(cache_key: str) -> str:
    """Generate a stable 32-character hex hash prefix for a cache identity."""
    return hashlib.sha256(cache_key.strip().encode("utf-8")).hexdigest()[:32]


def get_cookie_cache_dir() -> Path:
    """Lazy helper to get the cookie cache directory."""
    if _path := os.getenv("GEMINI_COOKIE_PATH"):
        return Path(_path)
    default = Path(tempfile.gettempdir()) / "gemini_webapi"
    getuid = getattr(os, "getuid", None)
    return default.with_name(f"{default.name}-{getuid()}") if getuid else default


def _ensure_private_cache_dir(directory: Path) -> None:
    """Create the cache directory private to the current user and reject symlinks."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "posix":
        return
    info = os.lstat(directory)
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise OSError(f"Cookie cache path is not a real directory: {directory}")
    if info.st_uid != os.geteuid():
        raise PermissionError(f"Cookie cache directory is owned by another user: {directory}")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.chmod(directory, 0o700)


class _CacheFileLock:
    """Cross-process advisory lock for one cookie cache file."""

    def __init__(self, target: Path) -> None:
        self._path = target.with_name(f"{target.name}.lock")
        self._fd: int | None = None

    def acquire(self) -> None:
        _ensure_private_cache_dir(self._path.parent)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._path, flags, 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                while True:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.05)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            with contextlib.suppress(OSError):
                os.chmod(self._path, 0o600)
            self._fd = fd
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)


def _read_cache_data(path: Path) -> dict[str, Any] | None:
    try:
        data = msgspec.json.decode(path.read_bytes())
    except (OSError, msgspec.DecodeError):
        return None
    return data if isinstance(data, dict) else None


def _read_rotation_schedule(path: Path) -> tuple[float | None, float | None]:
    data = _read_cache_data(path)
    if data is None:
        return None, None
    interval = data.get("rotation_interval")
    next_rotation_at = data.get("next_rotation_at")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or interval <= 0:
        interval = None
    if (
        isinstance(next_rotation_at, bool)
        or not isinstance(next_rotation_at, (int, float))
        or next_rotation_at <= 0
    ):
        next_rotation_at = None
    return (
        float(interval) if interval is not None else None,
        float(next_rotation_at) if next_rotation_at is not None else None,
    )


def _read_rotated_cookie_names(path: Path) -> list[str] | None:
    data = _read_cache_data(path)
    if data is None:
        return None
    names = data.get("rotated_cookies")
    if not isinstance(names, list):
        return None
    return sorted(
        {
            name
            for name in names
            if isinstance(name, str) and name and not is_volatile_cookie_name(name)
        }
    )


def _read_cached_entries(path: Path) -> list[dict[str, Any]]:
    """Read and validate cached Google cookie entries from a cache file."""
    data = _read_cache_data(path)
    if data is None or not isinstance(data.get("cookies"), list):
        return []
    entries: list[dict[str, Any]] = []
    now = time.time()
    for item in data["cookies"]:
        if not isinstance(item, dict):
            continue
        name, value = item.get("name"), item.get("value")
        if not isinstance(name, str) or not name or not isinstance(value, str):
            continue
        raw_domain = item.get("domain")
        domain = raw_domain if isinstance(raw_domain, str) and raw_domain else ".google.com"
        normalized_domain = domain.lstrip(".").lower()
        if normalized_domain != "google.com" and not normalized_domain.endswith(".google.com"):
            continue
        expires = item.get("expires")
        if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires:
            if expires < now:
                continue
        else:
            expires = None
        raw_path = item.get("path")
        entry_path = raw_path if isinstance(raw_path, str) and raw_path else "/"
        updated_at = item.get("updated_at")
        if (
            isinstance(updated_at, bool)
            or not isinstance(updated_at, (int, float))
            or updated_at <= 0
        ):
            updated_at = 0.0
        entries.append(
            {
                "name": name,
                "value": value,
                "domain": domain,
                "path": entry_path,
                "expires": expires,
                "updated_at": float(updated_at),
            }
        )
    return entries


def _apply_cached_entries(
    cookies: Cookies,
    entries: list[dict[str, Any]],
    *,
    only_names: Iterable[str] | None = None,
) -> None:
    allowed = set(only_names) if only_names is not None else None
    for entry in entries:
        name = entry["name"]
        if is_volatile_cookie_name(name):
            continue
        if allowed is not None and name not in allowed:
            continue
        if should_keep_local_cookie(cookies, entry):
            continue
        try:
            apply_cached_cookie_entry(cookies, entry)
        except Exception:
            continue


def _current_cookie_values(cookies: Cookies) -> dict[str, str]:
    return {str(cookie.name): str(cookie.value) for cookie in cookies.jar if cookie.name}


def _cookie_state_map(cookies: Cookies) -> dict[tuple[str, str, str], tuple[str, Any]]:
    state: dict[tuple[str, str, str], tuple[str, Any]] = {}
    for cookie in cookies.jar:
        key = (
            str(cookie.name),
            str(cookie.domain or "").lstrip(".").lower(),
            str(cookie.path or "/"),
        )
        state[key] = (str(cookie.value), cookie.expires)
    return state


def _changed_cookie_keys(
    before: dict[tuple[str, str, str], tuple[str, Any]], cookies: Cookies
) -> list[tuple[str, str, str]]:
    after = _cookie_state_map(cookies)
    changed: list[tuple[str, str, str]] = []
    for key, state in after.items():
        if before.get(key) != state:
            changed.append(key)
    for key in before:
        if key not in after:
            changed.append(key)
    return sorted(changed)


def _changed_cookie_names(
    before: dict[tuple[str, str, str], tuple[str, Any]], cookies: Cookies
) -> list[str]:
    return sorted({key[0] for key in _changed_cookie_keys(before, cookies)})


def _remove_cache_file(path: Path, verbose: bool = False) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as e:
        if verbose:
            logger.warning(f"Failed to clear cached cookies at {path}: {e}")
        return
    if verbose:
        logger.debug(f"Cleared cached cookies at {path}.")


def get_cookies_cache_path(
    cookies: Cookies | None = None,
    base_psid: str | None = None,
    verbose: bool = False,
    cache_key: str | None = None,
) -> Path | None:
    """Return the hashed cookie cache path for a base PSID or explicit ``cache_key``."""
    target_key = (
        cache_key or base_psid or (extract_cookie_value(cookies, COOKIE_1PSID) if cookies else None)
    )
    if not target_key:
        if verbose:
            logger.debug("Cookie cache path not applicable: cache identity not found.")
        return None

    return (
        get_cookie_cache_dir()
        / f"{COOKIE_CACHE_PREFIX}{_hash_cache_key(target_key)}{COOKIE_CACHE_EXTENSION}"
    )


_DEFAULT_ROTATION_INTERVAL = 600.0
_GEMINI_ORIGIN = f"{urlsplit(Endpoint.INIT).scheme}://{urlsplit(Endpoint.INIT).netloc}"
_GBAR_CONFIG_MARKER_RE = re.compile(r"gbar_\s*=\s*\{\s*CONFIG\s*:\s*")
_ROTATE_PAGE_INIT_RE = re.compile(
    r"""init\(\s*(?P<quote>['"])(?P<token>[^'"]+)(?P=quote)\s*,"""
    r"""\s*(?P<og_pid>-?[0-9]+(?:\.[0-9]+)?)\s*,"""
    r"""\s*(?:-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(?:-?[0-9]+(?:\.[0-9]+)?)\s*,"""
    r"""\s*(?P<interval>-?[0-9]+(?:\.[0-9]+)?)\s*\)"""
)


class RotationSettings(NamedTuple):
    page_url: str = Endpoint.ROTATE_COOKIES_PAGE
    og_pid: int = 0
    rot: int = 0
    exp_id: int = 0


class _RotationContext(NamedTuple):
    page_url: str
    og_pid: int
    token: str
    interval: float


_ROTATION_CONTEXTS: WeakKeyDictionary[AsyncSession, _RotationContext] = WeakKeyDictionary()


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _field(value: Any, index: int) -> Any:
    return value[index] if isinstance(value, list) and len(value) > index else None


def _parse_rotation_settings(text: str) -> RotationSettings | None:
    """Extract rotation URL and parameters from the init page's gbar CONFIG JSON."""
    marker = _GBAR_CONFIG_MARKER_RE.search(text)
    if marker is None:
        return None
    try:
        config, _ = json.JSONDecoder().raw_decode(text, marker.end())
    except json.JSONDecodeError:
        return None
    config0 = _field(config, 0)
    product = _field(config0, 0)
    rotate = _field(config0, 23)
    page = _field(rotate, 0)
    page_url = _field(page, 3)
    og_pid = _as_int(_field(product, 5))
    rot = _as_int(_field(rotate, 1))
    exp_id = _as_int(_field(rotate, 5))
    if (
        not isinstance(page_url, str)
        or not page_url
        or og_pid is None
        or rot is None
        or exp_id is None
    ):
        return None
    return RotationSettings(page_url=page_url, og_pid=og_pid, rot=rot, exp_id=exp_id)


def _rotation_request(settings: RotationSettings) -> tuple[str, dict[str, str]]:
    params = {
        "og_pid": str(settings.og_pid),
        "rot": str(settings.rot),
        "origin": _GEMINI_ORIGIN,
        "exp_id": str(settings.exp_id),
    }
    return f"{settings.page_url}?{urlencode(params)}", params


def _parse_rotation_interval(text: Any) -> float | None:
    """Extract the next rotation interval from a RotateCookies response body."""
    if not isinstance(text, str):
        return None
    try:
        payload = extract_json_from_response(text)
    except (TypeError, ValueError):
        return None
    for item in payload:
        if (
            isinstance(item, list)
            and len(item) >= 2
            and item[0] == "identity.hfcr"
            and isinstance(item[1], (int, float))
            and not isinstance(item[1], bool)
        ):
            return max(60.0, float(item[1]))
    return None


async def _get_rotation_context(
    client: AsyncSession,
    verbose: bool,
    settings: RotationSettings,
) -> _RotationContext:
    context = _ROTATION_CONTEXTS.get(client)
    if context is not None:
        return context

    page_url, params = _rotation_request(settings)
    response = await client.get(
        settings.page_url,
        params=params,
        headers=Headers.ROTATE_COOKIES_PAGE.value,
    )
    if verbose:
        logger.debug(
            f"HTTP Request: GET {page_url} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
        )
    if response.status_code == 401:
        raise AuthError(f"Cookie rotation page failed with status {response.status_code}")
    response.raise_for_status()
    text = response.text if isinstance(response.text, str) else ""
    match = _ROTATE_PAGE_INIT_RE.search(text)
    if not match:
        raise ValueError("RotateCookiesPage did not contain init parameters.")
    context = _RotationContext(
        page_url=page_url,
        og_pid=int(float(match.group("og_pid"))),
        token=match.group("token"),
        interval=max(60.0, float(match.group("interval"))),
    )
    _ROTATION_CONTEXTS[client] = context
    return context


async def rotate_1psidts(
    client: AsyncSession,
    base_psid: str | None = None,
    verbose: bool = False,
    cache_key: str | None = None,
    rotation_settings: RotationSettings | None = None,
    defer_if_unscheduled: bool = False,
) -> tuple[str | None, float | None]:
    """Refresh the __Secure-1PSIDTS cookie and return it with the seconds until next rotation."""
    path = get_cookies_cache_path(
        client.cookies, base_psid=base_psid, verbose=verbose, cache_key=cache_key
    )
    if path is None:
        return None, None

    lock = _CacheFileLock(path)
    acquire_state = threading.Lock()
    acquired = False
    cancelled = False

    def acquire_cache_lock() -> None:
        nonlocal acquired
        lock.acquire()
        with acquire_state:
            if cancelled:
                release_now = True
            else:
                acquired = True
                release_now = False
        if release_now:
            lock.release()

    acquire_task = asyncio.ensure_future(asyncio.to_thread(acquire_cache_lock))
    try:
        await asyncio.shield(acquire_task)
    except asyncio.CancelledError:
        # A worker thread cannot be interrupted, so it may still finish acquiring
        # the file lock after this coroutine is cancelled. Coordinate through the
        # worker state so whichever side finishes second releases the lock.
        with acquire_state:
            cancelled = True
            release_now = acquired
            acquired = False
        if release_now:
            lock.release()
        raise

    try:
        settings = rotation_settings or RotationSettings()
        had_context = client in _ROTATION_CONTEXTS
        context_failure_now = time.time()
        cached_interval, next_rotation_at = _read_rotation_schedule(path)
        try:
            context = await _get_rotation_context(client, verbose=verbose, settings=settings)
        except Exception:
            if next_rotation_at is None or context_failure_now >= next_rotation_at:
                failed_interval = max(60.0, (cached_interval or _DEFAULT_ROTATION_INTERVAL) * 2)
                with contextlib.suppress(OSError):
                    _save_cookies_unlocked(
                        client.cookies,
                        path,
                        previous=_current_cookie_values(client.cookies),
                        rotation_interval=failed_interval,
                        next_rotation_at=time.time() + failed_interval,
                    )
            raise
        now = time.time()
        if next_rotation_at is not None:
            if now < next_rotation_at:
                if entries := _read_cached_entries(path):
                    _apply_cached_entries(
                        client.cookies,
                        entries,
                        only_names=_read_rotated_cookie_names(path),
                    )
                remaining = next_rotation_at - now
                if verbose:
                    logger.debug(f"Rotation skipped, next attempt due in {remaining:.0f}s.")
                return extract_cookie_value(client.cookies, COOKIE_1PSIDTS), remaining
        elif defer_if_unscheduled:
            if entries := _read_cached_entries(path):
                _apply_cached_entries(
                    client.cookies,
                    entries,
                    only_names=_read_rotated_cookie_names(path),
                )
            deferred_interval = max(60.0, cached_interval or _DEFAULT_ROTATION_INTERVAL)
            with contextlib.suppress(OSError):
                _save_cookies_unlocked(
                    client.cookies,
                    path,
                    previous=_current_cookie_values(client.cookies),
                    rotation_interval=deferred_interval,
                    next_rotation_at=now + deferred_interval,
                )
            if verbose:
                logger.debug(
                    f"Rotation deferred, no schedule found; next attempt in {deferred_interval:g}s."
                )
            return extract_cookie_value(client.cookies, COOKIE_1PSIDTS), deferred_interval
        elif path.is_file() and now - path.stat().st_mtime <= 60:
            if entries := _read_cached_entries(path):
                _apply_cached_entries(
                    client.cookies,
                    entries,
                    only_names=_read_rotated_cookie_names(path),
                )
            if verbose:
                logger.debug("Rotation skipped, cache is still fresh (< 60s).")
            return extract_cookie_value(client.cookies, COOKIE_1PSIDTS), None

        current_interval = max(60.0, cached_interval or context.interval)
        with contextlib.suppress(OSError):
            _save_cookies_unlocked(
                client.cookies,
                path,
                previous=_current_cookie_values(client.cookies),
                rotation_interval=current_interval,
                next_rotation_at=time.time() + current_interval,
            )

        if not had_context:
            await asyncio.sleep(random.uniform(0, 1))

        before_cookie_state = _cookie_state_map(client.cookies)
        previous_cookie_values = _current_cookie_values(client.cookies)
        headers = {
            **Headers.ROTATE_COOKIES.value,
            "Referer": context.page_url,
        }
        page = urlsplit(context.page_url)
        rotate_url = (
            f"{page.scheme}://{page.netloc}/RotateCookies"
            if page.scheme and page.netloc
            else Endpoint.ROTATE_COOKIES
        )
        try:
            response = await client.post(
                url=rotate_url,
                headers=headers,
                data=msgspec.json.encode([context.og_pid, context.token]).decode("utf-8"),
            )
            if verbose:
                logger.debug(
                    f"HTTP Request: POST {rotate_url} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
                )
            # Parse ``identity.hfcr`` from the body regardless of HTTP status (including
            # 429) and use it as the next delay. A response without a parseable interval
            # and network failures enter the silent exponential backoff branch below,
            # matching the live page's cookie-rotation error handling.
            rotation_interval = _parse_rotation_interval(getattr(response, "text", None))
            if rotation_interval is None:
                raise ValueError("Cookie rotation response did not contain a rotation interval.")
        except Exception:
            failed_interval = max(60.0, current_interval * 2)
            with contextlib.suppress(OSError):
                _save_cookies_unlocked(
                    client.cookies,
                    path,
                    previous=previous_cookie_values,
                    rotation_interval=failed_interval,
                    next_rotation_at=time.time() + failed_interval,
                )
            return extract_cookie_value(client.cookies, COOKIE_1PSIDTS), failed_interval

        effective_interval = rotation_interval or current_interval
        changed_keys = _changed_cookie_keys(before_cookie_state, client.cookies)
        changed_names = sorted({key[0] for key in changed_keys})
        now = time.time()
        for key in changed_keys:
            if not is_volatile_cookie_name(key[0]):
                mark_cookie_updated(client.cookies, key, now)
        _save_cookies_unlocked(
            client.cookies,
            path,
            verbose=verbose,
            rotation_interval=effective_interval,
            next_rotation_at=time.time() + effective_interval,
            rotated_cookie_names=changed_names or None,
        )
        if rotation_interval is None:
            if verbose:
                logger.debug(
                    f"Rotation response did not contain identity.hfcr; next attempt in {effective_interval:g}s."
                )
        elif response.status_code != 200:
            logger.warning(
                f"Cookie rotation returned HTTP {response.status_code}; retrying in {effective_interval:g}s."
            )

        if new_1psidts := extract_cookie_value(client.cookies, COOKIE_1PSIDTS):
            return new_1psidts, rotation_interval

        cookie_names = [c.name for c in client.cookies.jar]
        logger.debug(
            f"Rotation completed but __Secure-1PSIDTS not found. Response cookies: {cookie_names}"
        )
        return None, rotation_interval
    finally:
        lock.release()


def clear_cookies_cache(
    cookies: Cookies | None = None,
    base_psid: str | None = None,
    verbose: bool = False,
    cache_key: str | None = None,
) -> None:
    """Delete the cached cookies for a base PSID or explicit ``cache_key``."""
    path = get_cookies_cache_path(
        cookies, base_psid=base_psid, verbose=verbose, cache_key=cache_key
    )
    if path is None or not path.is_file():
        return
    lock = _CacheFileLock(path)
    try:
        lock.acquire()
        _remove_cache_file(path, verbose=verbose)
    except OSError as e:
        if verbose:
            logger.warning(f"Failed to clear cached cookies at {path}: {e}")
    finally:
        lock.release()


def _save_cookies_unlocked(
    cookies: Cookies,
    path: Path,
    *,
    verbose: bool = False,
    previous: Mapping[str, str] | None = None,
    rotation_interval: float | None = None,
    next_rotation_at: float | None = None,
    rotated_cookie_names: Iterable[str] | None = None,
) -> None:
    """Save cookies while preserving newer cache entries from concurrent clients."""
    existing_data = _read_cache_data(path)
    if rotation_interval is None or next_rotation_at is None:
        stored_interval, stored_next = _read_rotation_schedule(path)
        rotation_interval = stored_interval if rotation_interval is None else rotation_interval
        next_rotation_at = stored_next if next_rotation_at is None else next_rotation_at
    existing = {entry["name"]: entry for entry in _read_cached_entries(path)}
    merged = dict(existing)
    existing_rotated_raw = (existing_data or {}).get("rotated_cookies")
    rotated_names: set[str] = (
        {
            name
            for name in existing_rotated_raw
            if isinstance(name, str) and name and not is_volatile_cookie_name(name)
        }
        if isinstance(existing_rotated_raw, list)
        else set()
    )
    if rotated_cookie_names is not None:
        rotated_names.update(
            name
            for name in rotated_cookie_names
            if isinstance(name, str) and name and not is_volatile_cookie_name(name)
        )
    now = time.time()
    present_names: set[str] = set()
    for cookie in cookies.jar:
        is_auth_cookie = cookie.name in [COOKIE_1PSID, COOKIE_1PSIDTS]
        domain = cookie.domain.lstrip(".").lower() if cookie.domain else ""
        is_google_domain = domain == "google.com" or domain.endswith(".google.com")
        if not is_google_domain or not (
            is_auth_cookie or cookie.expires is None or not cookie.is_expired()
        ):
            continue
        present_names.add(cookie.name)
        current = existing.get(cookie.name)
        local_key = (cookie.name, domain, cookie.path or "/")
        local_updated_ts = cookie_updated_at(cookies, local_key)
        cache_updated = current.get("updated_at") if current is not None else None
        cache_updated_ts = (
            float(cache_updated)
            if isinstance(cache_updated, (int, float)) and not isinstance(cache_updated, bool)
            else 0.0
        )
        differs_from_cache = current is not None and (
            current["value"] != cookie.value or current.get("expires") != cookie.expires
        )
        unchanged_since_previous = (
            previous is not None and previous.get(cookie.name) == cookie.value
        )
        # A newer cache value written by another process wins over an older
        # local snapshot, even when that snapshot differs from our seed values.
        if differs_from_cache and (
            (local_updated_ts > 0 and local_updated_ts <= cache_updated_ts)
            or (unchanged_since_previous and local_updated_ts <= cache_updated_ts)
        ):
            if cookie.name and not is_volatile_cookie_name(cookie.name):
                rotated_names.add(cookie.name)
            continue
        if differs_from_cache and not is_volatile_cookie_name(cookie.name):
            rotated_names.add(cookie.name)
        elif (
            previous is not None
            and previous.get(cookie.name) != cookie.value
            and not is_volatile_cookie_name(cookie.name)
        ):
            # A value changed since this client seeded its snapshot (for example
            # a response-rotated __Secure-1PSID persisted outside RotateCookies).
            rotated_names.add(cookie.name)
        if (
            current is not None
            and current["value"] == cookie.value
            and current.get("expires") == cookie.expires
        ):
            updated_at = float(current.get("updated_at") or 0.0)
        else:
            updated_at = now
        merged[cookie.name] = {
            "name": cookie.name,
            "value": cookie.value,
            "domain": cookie.domain,
            "path": cookie.path,
            "expires": cookie.expires,
            "updated_at": updated_at,
        }

    if previous is not None:
        for name in list(merged):
            if name in previous and name not in present_names:
                merged.pop(name, None)
                rotated_names.discard(name)

    if not merged and previous is None:
        return
    cookie_list = [merged[name] for name in sorted(merged)]
    cache_data: dict[str, Any] = {"cookies": cookie_list}
    if rotation_interval is not None:
        cache_data["rotation_interval"] = rotation_interval
    if next_rotation_at is not None:
        cache_data["next_rotation_at"] = next_rotation_at
    if rotated_cookie_names is not None or isinstance(existing_rotated_raw, list) or rotated_names:
        cache_data["rotated_cookies"] = sorted(rotated_names)
    encoded = msgspec.json.encode(cache_data)
    _ensure_private_cache_dir(path.parent)
    atomic_write_bytes(path, encoded)

    if verbose:
        logger.debug(f"Saved cookies to cache successfully ({len(cookie_list)} cookies).")


def save_cookies(
    cookies: Cookies,
    base_psid: str | None = None,
    verbose: bool = False,
    cache_key: str | None = None,
    previous: Mapping[str, str] | None = None,
) -> None:
    """Save persistent cookies to the cache file pinned by a base PSID or ``cache_key``."""
    target_key = cache_key or base_psid or extract_cookie_value(cookies, COOKIE_1PSID)
    if not target_key:
        if verbose:
            logger.debug("Skipping saving cookies: cache identity not found.")
        return
    path = get_cookies_cache_path(
        cookies,
        base_psid=base_psid,
        verbose=verbose,
        cache_key=cache_key,
    )
    if path is None:
        return
    lock = _CacheFileLock(path)
    lock.acquire()
    try:
        _save_cookies_unlocked(cookies, path, verbose=verbose, previous=previous)
    finally:
        lock.release()
