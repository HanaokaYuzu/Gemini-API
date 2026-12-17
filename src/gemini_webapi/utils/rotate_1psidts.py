import asyncio
import contextlib
import hashlib
import os
import stat
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
from .logger import logger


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


def _read_cached_entries(path: Path) -> list[dict[str, Any]]:
    """Read and validate cached Google cookie entries from a cache file."""
    try:
        data = msgspec.json.decode(path.read_bytes())
    except (OSError, msgspec.DecodeError):
        return []
    if not isinstance(data, dict) or not isinstance(data.get("cookies"), list):
        return []
    entries: list[dict[str, Any]] = []
    now = time.time()
    for item in data["cookies"]:
        if not isinstance(item, dict):
            continue
        name, value = item.get("name"), item.get("value")
        if not isinstance(name, str) or not name or not isinstance(value, str) or not value:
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
        entries.append(
            {
                "name": name,
                "value": value,
                "domain": domain,
                "path": entry_path,
                "expires": expires,
            }
        )
    return entries


def _apply_cached_entries(cookies: Cookies, entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        try:
            cookies.set(
                entry["name"],
                entry["value"],
                domain=entry["domain"],
                path=entry["path"],
                secure=True,
            )
        except Exception:
            continue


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


async def rotate_1psidts(
    client: AsyncSession,
    base_psid: str | None = None,
    verbose: bool = False,
    cache_key: str | None = None,
) -> str | None:
    """Refresh the __Secure-1PSIDTS cookie and store the refreshed cookie value in cache file.

    Parameters
    ----------
    client : `curl_cffi.requests.AsyncSession`
        The shared async session to use for the request.
    base_psid : `str`, optional
        The base __Secure-1PSID used to pin the cache file across rotations.
    verbose: `bool`, optional
        If `True`, will print more infomation in logs.
    cache_key : `str`, optional
        Stable cache identity used instead of ``base_psid`` (for browser-imported cookies).

    Returns
    -------
    `str | None`
        New value of the __Secure-1PSIDTS cookie if rotation was successful.

    Raises
    ------
    `gemini_webapi.AuthError`
        If request failed with 401 Unauthorized.
    `curl_cffi.requests.exceptions.HTTPError`
        If request failed with other status codes.

    """
    path = get_cookies_cache_path(
        client.cookies, base_psid=base_psid, verbose=verbose, cache_key=cache_key
    )
    if path is None:
        return None

    lock = _CacheFileLock(path)
    await asyncio.to_thread(lock.acquire)
    try:
        # Check if the cache file was modified in the last minute to avoid 429 Too Many Requests
        if path.is_file() and time.time() - path.stat().st_mtime <= 60:
            if entries := _read_cached_entries(path):
                _apply_cached_entries(client.cookies, entries)
            if verbose:
                logger.debug("Rotation skipped, cache is still fresh (< 60s).")
            return extract_cookie_value(client.cookies, COOKIE_1PSIDTS)

        response = await client.post(
            url=Endpoint.ROTATE_COOKIES,
            headers=Headers.ROTATE_COOKIES.value,
            data='[000,"-0000000000000000000"]',
        )
        if verbose:
            logger.debug(
                f"HTTP Request: POST {Endpoint.ROTATE_COOKIES} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
            )
        if response.status_code == 401:
            _remove_cache_file(path, verbose=verbose)
            raise AuthError(f"Cookie rotation failed with status {response.status_code}")
        response.raise_for_status()

        _save_cookies_unlocked(client.cookies, path, verbose=verbose)
        if new_1psidts := extract_cookie_value(client.cookies, COOKIE_1PSIDTS):
            return new_1psidts

        cookie_names = [c.name for c in client.cookies.jar]
        logger.debug(
            f"Rotation completed but __Secure-1PSIDTS not found. Response cookies: {cookie_names}"
        )
        return None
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
) -> None:
    """Save cookies while preserving newer cache entries from concurrent clients."""
    existing = {entry["name"]: entry for entry in _read_cached_entries(path)}
    merged = dict(existing)
    for cookie in cookies.jar:
        is_auth_cookie = cookie.name in [COOKIE_1PSID, COOKIE_1PSIDTS]
        domain = cookie.domain.lstrip(".").lower() if cookie.domain else ""
        is_google_domain = domain == "google.com" or domain.endswith(".google.com")
        if not is_google_domain or not (
            is_auth_cookie or cookie.expires is None or not cookie.is_expired()
        ):
            continue
        current = existing.get(cookie.name)
        # If this client never changed the cookie since init, a newer value
        # written by another process should not be overwritten with our stale copy.
        if (
            previous is not None
            and current is not None
            and previous.get(cookie.name) == cookie.value
            and current["value"] != cookie.value
        ):
            continue
        merged[cookie.name] = {
            "name": cookie.name,
            "value": cookie.value,
            "domain": cookie.domain,
            "path": cookie.path,
            "expires": cookie.expires,
        }

    if not merged:
        return
    cookie_list = [merged[name] for name in sorted(merged)]
    cache_data = {"cookies": cookie_list}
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
