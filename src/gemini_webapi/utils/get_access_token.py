import contextlib
import re
import time
from http.cookiejar import Cookie
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse

import msgspec
from curl_cffi import CurlFollow, CurlHttpVersion
from curl_cffi.curl import CurlError
from curl_cffi.requests import AsyncSession, BrowserTypeLiteral, Cookies, Response
from curl_cffi.requests.exceptions import (
    ConnectionError as CurlConnectionError,
)
from curl_cffi.requests.exceptions import (
    HTTPError,
)
from curl_cffi.requests.exceptions import (
    Timeout as CurlTimeout,
)

from gemini_webapi.constants import (
    BROWSER_COOKIE_CACHE_KEY,
    BROWSER_TYPE,
    COOKIE_1PSID,
    COOKIE_1PSIDTS,
    Endpoint,
    Headers,
    format_http_version,
)
from gemini_webapi.exceptions import (
    AuthError,
    TemporarilyBlockedError,
)
from gemini_webapi.exceptions import (
    TimeoutError as GeminiTimeoutError,
)

from .cookie_store import (
    SharedCookieSession,
    bind_session_cookies,
    clone_cookie,
    clone_cookies,
)
from .decorators import (
    execute_with_retry,
    is_transient_network_error,
)
from .load_browser_cookies import HAS_BC3, load_browser_cookies
from .logger import logger
from .rotate_1psidts import (
    RotationSettings,
    _parse_rotation_settings,
    extract_cookie_value,
    get_cookies_cache_path,
)
from .urls import with_authuser


class InitPayload(NamedTuple):
    """Parsed init-page values shared by the init and session records."""

    access_token: str | None
    build_label: str | None
    session_id: str | None
    language: str | None
    push_id: str | None
    server_token: str | None
    api_key: str | None
    client_pctx: str | None
    skill_push_id: str | None
    model_slugs: list[str]
    obfuscated_gaia_id: str | None
    process_session_base_url: str | None
    upload_base_url: str | None
    rotation_settings: RotationSettings | None
    drive_api_key: str | None
    is_viewer_logged_in: bool


class InitSession(NamedTuple):
    """Everything a successful init attempt produced.

    Attributes
    ----------
    access_token: `str | None`
        The access token used for authenticated requests. Guest sessions have none.
    build_label: `str | None`
        Frontend build label sent with requests.
    session_id: `str | None`
        Frontend session identifier sent with requests.
    language: `str | None`
        Account language.
    push_id: `str | None`
        File upload push id.
    client: `curl_cffi.requests.AsyncSession`
        The session that succeeded, so the caller can reuse its TLS connection.
    cookie_source: `str`
        Name of the cookie group that produced this session - "Cache (account)",
        "Cache (browser)", "Shared live jar", "Base cookies", "Browser cookies (firefox)",
        or "Guest", optionally suffixed with " + preflight cookies". A session is accepted
        as soon as it yields an access token, which an unauthenticated one does too, so the
        caller needs to know which group to blame when the session turns out to be unusable.
    base_psid: `str | None`
        The base ``__Secure-1PSID`` that identifies the persistent cookie cache entry
        for directly supplied cookies.
    cache_key: `str | None`
        Stable cache identity used instead of ``base_psid``, such as the dedicated
        browser-imported cookie cache key.
    obfuscated_gaia_id: `str | None`
        Obfuscated Gaia ID from the init page configuration.
    upload_base_url: `str | None`
        Upload base URL from the init page configuration.
    rotation_settings: `RotationSettings | None`
        Cookie rotation page URL and parameters from the init page config.
    drive_api_key: `str | None`
        Google Drive browser API key from the init page configuration.
    is_viewer_logged_in: `bool`
        Whether the init page was rendered for a signed-in viewer.
        The web app uses this flag to decide whether viewer-only APIs such as
        user preferences are available.

    """

    access_token: str | None
    build_label: str | None
    session_id: str | None
    language: str | None
    push_id: str | None
    server_token: str | None
    api_key: str | None
    client_pctx: str | None
    skill_push_id: str | None
    model_slugs: list[str]
    obfuscated_gaia_id: str | None
    process_session_base_url: str | None
    upload_base_url: str | None
    rotation_settings: RotationSettings | None
    client: AsyncSession
    cookie_source: str
    base_psid: str | None
    cache_key: str | None
    drive_api_key: str | None = None
    is_viewer_logged_in: bool = False


_DOMAIN_NAME = "google.com"
_COOKIE_DOMAIN = f".{_DOMAIN_NAME}"
_COOKIE_PATH = "/"

# Candidate labels for the cookie group that produced a session.
_CACHE_SOURCE = "Cache (account)"
_CACHE_BROWSER_SOURCE = "Cache (browser)"
_LIVE_JAR_SOURCE = "Shared live jar"
_BASE_COOKIES_SOURCE = "Base cookies"
_BROWSER_SOURCE_PREFIX = "Browser cookies"
_GUEST_SOURCE = "Guest"

_ACCESS_TOKEN_RE = re.compile(r'"SNlM0e":\s*"((?:[^"\\]|\\.)*)"')
_BUILD_LABEL_RE = re.compile(r'"cfb2h":\s*"((?:[^"\\]|\\.)*)"')
_SESSION_ID_RE = re.compile(r'"FdrFJe":\s*"((?:[^"\\]|\\.)*)"')
_LANGUAGE_RE = re.compile(r'"TuX5cc":\s*"((?:[^"\\]|\\.)*)"')
_PUSH_ID_RE = re.compile(r'"qKIAYe":\s*"((?:[^"\\]|\\.)*)"')
_SERVER_TOKEN_RE = re.compile(r'"PI9WOb":\s*"((?:[^"\\]|\\.)*)"')
_API_KEY_RE = re.compile(r'"d2zJAe":\s*"((?:[^"\\]|\\.)*)"')
_DRIVE_API_KEY_RE = re.compile(r'\\?"ypY7lb\\?"\s*:\s*\\?"((?:[^"\\]|\\.)+?)\\?"')
_VIEWER_LOGGED_IN_RE = re.compile(r'"Lz8rbb"\s*:\s*(true|false)')
_CLIENT_PCTX_RE = re.compile(r'\\?"Ylro7b\\?"\s*:\s*\\?"((?:[^"\\]|\\.)+?)\\?"')
_SKILL_PUSH_ID_RE = re.compile(r'\\?"45785737\\?"\s*:\s*\\?"(feeds/(?:[^"\\]|\\.)+?)\\?"')
_SKILL_PUSH_FLAG_RE = re.compile(r'\\?"45785736\\?"\s*:\s*(true|false)')
_SKILL_PUSH_FALLBACK_RE = re.compile(r'\\?"KnDnFf\\?"\s*:\s*\\?"(feeds/(?:[^"\\]|\\.)+?)\\?"')
_OBFUSCATED_GAIA_ID_RE = re.compile(r'\\?"W3Yyqf\\?"\s*:\s*\\?"([0-9]{20,})\\?"')
_UPLOAD_BASE_RE = re.compile(r'\\?"h1eoVe\\?"\s*:\s*\\?"(https?:\\?/\\?/(?:[^"\\]|\\.)+?)\\?"')
_PROCESS_SESSION_BASE_RE = re.compile(
    r'\\?"(GK6dn|HUGLxb)\\?"\s*:\s*\\?"(https?:\\?/\\?/(?:[^"\\]|\\.)+?)\\?"'
)
_MODEL_SLUG_RE = re.compile(r'"(gemini-[0-9]+(?:\.[0-9]+)?-[a-z0-9-]+)"')


def _unescape_value(value: str) -> str:
    """Decode JSON-style escapes (for example ``\\u003d`` -> ``=``)."""
    try:
        return msgspec.json.decode(f'"{value}"')
    except Exception:
        return value


def _jar_signature(jar: Cookies) -> frozenset[tuple[str, str]]:
    """Build a hashable identity of a cookie jar to avoid sending duplicated requests."""
    return frozenset((str(c.name), str(c.value)) for c in jar.jar)


def _jar_set(
    jar: Cookies,
    name: str,
    value: str,
    domain: str,
    path: str = _COOKIE_PATH,
    secure: bool = True,
    *,
    expires: float | int | None = None,
    discard: bool | None = None,
    rest: dict[str, Any] | None = None,
) -> None:
    """Set a cookie while keeping ``__Host-`` host-only and preserving metadata."""
    expires_ts = (
        int(expires)
        if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires > 0
        else None
    )
    is_discard = expires_ts is None if discard is None else bool(discard)
    rest_data: dict[str, str] = (
        {str(key): ("" if val is None else str(val)) for key, val in rest.items()}
        if rest is not None
        else {"HttpOnly": ""}
    )
    if name.startswith("__Host-"):
        host = str(domain or "").strip()
        if not host or host.lstrip(".").lower() == _DOMAIN_NAME:
            host = "accounts.google.com"
        else:
            host = host.removeprefix(".")
        jar.jar.set_cookie(
            Cookie(
                version=0,
                name=name,
                value=value,
                port=None,
                port_specified=False,
                domain=host,
                domain_specified=False,
                domain_initial_dot=False,
                path="/",
                path_specified=True,
                secure=True,
                expires=expires_ts,
                discard=is_discard,
                comment=None,
                comment_url=None,
                rest=rest_data,
                rfc2109=False,
            )
        )
        return
    jar.jar.set_cookie(
        Cookie(
            version=0,
            name=name,
            value=value,
            port=None,
            port_specified=False,
            domain=domain,
            domain_specified=bool(domain),
            domain_initial_dot=str(domain).startswith("."),
            path=path,
            path_specified=bool(path),
            secure=bool(secure),
            expires=expires_ts,
            discard=is_discard,
            comment=None,
            comment_url=None,
            rest=rest_data,
            rfc2109=False,
        )
    )


def _to_jar(base_cookies: dict | Cookies) -> Cookies:
    """Normalize user provided cookies into a `Cookies` jar, dropping expired ones."""
    jar = Cookies()
    if isinstance(base_cookies, Cookies):
        for cookie in base_cookies.jar:
            if not cookie.is_expired():
                jar.jar.set_cookie(clone_cookie(cookie))
    else:
        for name, value in base_cookies.items():
            if value is not None:
                _jar_set(
                    jar,
                    name,
                    value,
                    domain=(
                        "accounts.google.com" if name.startswith("__Host-") else _COOKIE_DOMAIN
                    ),
                    path=_COOKIE_PATH,
                    secure=True,
                )

    return jar


def _load_cached_jar(
    cache_file: Path, jar: Cookies | None = None, verbose: bool = False
) -> Cookies | None:
    """Load non-expired cookies from a cache file, layered on top of `jar` if provided.

    Returns `None` if the cache file is unusable, so the caller can fall back to other sources.
    """
    try:
        content = cache_file.read_text().strip()
    except OSError as e:
        logger.warning(f"Failed to read cached cookies: {e}")
        return None

    if not content:
        if verbose:
            logger.debug("Skipping loading cached cookies. Cache file is empty.")
        return None

    try:
        cookies_data = msgspec.json.decode(content)
    except Exception as e:
        logger.warning(f"Failed to parse cached cookies as JSON: {e}")
        return None

    if not isinstance(cookies_data, dict) or not isinstance(cookies_data.get("cookies"), list):
        logger.warning("Failed to load cached cookies: unexpected cache file format.")
        return None
    cookies_data = cookies_data["cookies"]

    result = clone_cookies(jar) if jar is not None else Cookies()
    now = time.time()
    for cookie in cookies_data:
        if not isinstance(cookie, dict):
            continue
        name, value = cookie.get("name"), cookie.get("value")
        if not isinstance(name, str) or not name or not isinstance(value, str):
            continue

        expires = cookie.get("expires")
        if (
            isinstance(expires, (int, float))
            and not isinstance(expires, bool)
            and expires
            and expires < now
        ):
            continue

        raw_domain = cookie.get("domain")
        domain = (
            raw_domain
            if isinstance(raw_domain, str) and raw_domain
            else ("accounts.google.com" if name.startswith("__Host-") else _COOKIE_DOMAIN)
        )
        normalized_domain = domain.lstrip(".").lower()
        if normalized_domain != _DOMAIN_NAME and not normalized_domain.endswith(f".{_DOMAIN_NAME}"):
            continue
        raw_path = cookie.get("path")
        path = raw_path if isinstance(raw_path, str) and raw_path else _COOKIE_PATH
        try:
            _jar_set(
                result,
                name,
                value,
                domain=domain,
                path=path,
                secure=True,
                expires=expires,
            )
        except Exception:
            continue

    return result


def _jar_from_browser_cookies(cookie_list: list[dict]) -> Cookies:
    """Build a complete cookie jar from a browser export.

    The new ``processSession`` transport signs requests with ``SAPISID`` /
    ``__Secure-1PAPISID`` and the BotGuard sidecar needs the full signed-in
    cookie set, so browser-sourced sessions must keep every Google cookie
    rather than only ``__Secure-1PSID`` / ``__Secure-1PSIDTS``.
    """
    jar = Cookies()
    now = time.time()
    for cookie in cookie_list:
        name = cookie.get("name")
        value = cookie.get("value")
        if not name or not isinstance(value, str):
            continue
        domain = str(
            cookie.get("domain")
            or ("accounts.google.com" if str(name).startswith("__Host-") else _COOKIE_DOMAIN)
        )
        normalized_domain = domain.lstrip(".").lower()
        if normalized_domain != "google.com" and not normalized_domain.endswith(".google.com"):
            continue
        expires = cookie.get("expires")
        if isinstance(expires, (int, float)) and expires and expires < now:
            continue
        _jar_set(
            jar,
            str(name),
            str(value),
            domain=domain,
            path=str(cookie.get("path") or _COOKIE_PATH),
            secure=True,
            expires=expires,
        )
    return jar


def _fill_missing(jar: Cookies, extra: Cookies) -> Cookies:
    """Complete `jar` with cookies from `extra` that it doesn't already carry.

    Values already present in `jar` always win, so cached or user provided cookies
    never get overwritten by freshly issued anonymous ones.
    """
    merged = clone_cookies(jar)
    known = {str(c.name) for c in jar.jar}
    for cookie in extra.jar:
        if str(cookie.name) not in known:
            _jar_set(
                merged,
                str(cookie.name),
                str(cookie.value),
                domain=cookie.domain,
                path=cookie.path,
                secure=cookie.secure,
                expires=cookie.expires,
                discard=cookie.discard,
                rest=getattr(cookie, "_rest", None),
            )

    return merged


async def _send_request(
    client: AsyncSession,
    cookies: dict | Cookies,
    verbose: bool = False,
    authuser: int = 0,
) -> Response:
    """Send http request with provided cookies using a shared session."""
    client.cookies.clear()
    if isinstance(cookies, Cookies):
        client.cookies.update(cookies)
    else:
        for k, v in cookies.items():
            client.cookies.set(k, v, domain=_COOKIE_DOMAIN, secure=True)

    init_url = with_authuser(str(Endpoint.INIT), authuser)
    response = await client.get(init_url, headers=Headers.GEMINI.value)
    if verbose:
        logger.debug(
            f"HTTP Request: GET {init_url} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
        )
    response.raise_for_status()
    return response


def _extract_payload(response: Response) -> InitPayload | None:
    """Extract init values from an init response, or `None` if the page carries none of them."""
    text = response.text
    access_token = _ACCESS_TOKEN_RE.search(text)
    build_label = _BUILD_LABEL_RE.search(text)
    session_id = _SESSION_ID_RE.search(text)
    language = _LANGUAGE_RE.search(text)
    push_id = _PUSH_ID_RE.search(text)
    server_token = _SERVER_TOKEN_RE.search(text)
    api_key = _API_KEY_RE.search(text)
    drive_api_key = _DRIVE_API_KEY_RE.search(text)
    viewer_logged_in = _VIEWER_LOGGED_IN_RE.search(text)
    client_pctx = _CLIENT_PCTX_RE.search(text)
    skill_push_id = _SKILL_PUSH_ID_RE.search(text)
    skill_push_flag = _SKILL_PUSH_FLAG_RE.search(text)
    use_fallback = not skill_push_id or (
        skill_push_flag is not None and skill_push_flag.group(1) == "false"
    )
    if use_fallback and (fallback_skill_push_id := _SKILL_PUSH_FALLBACK_RE.search(text)):
        skill_push_id = fallback_skill_push_id
    obfuscated_gaia_id = _OBFUSCATED_GAIA_ID_RE.search(text)
    upload_base = _UPLOAD_BASE_RE.search(text)
    rotation_settings = _parse_rotation_settings(text)
    process_session_values: dict[str, str] = {}
    for key, url in _PROCESS_SESSION_BASE_RE.findall(text):
        process_session_values.setdefault(key, url)
    process_session_base = None
    for key in ("GK6dn", "HUGLxb"):
        if url := process_session_values.get(key):
            process_session_base = _unescape_value(url)
            break
    model_slugs = sorted(set(_MODEL_SLUG_RE.findall(text)))
    if not (access_token or build_label or session_id or language or push_id):
        return None

    return InitPayload(
        access_token=_unescape_value(access_token.group(1)) if access_token else None,
        build_label=_unescape_value(build_label.group(1)) if build_label else None,
        session_id=_unescape_value(session_id.group(1)) if session_id else None,
        language=_unescape_value(language.group(1)) if language else None,
        push_id=_unescape_value(push_id.group(1)) if push_id else None,
        server_token=_unescape_value(server_token.group(1)) if server_token else None,
        api_key=_unescape_value(api_key.group(1)) if api_key else None,
        client_pctx=_unescape_value(client_pctx.group(1)) if client_pctx else None,
        skill_push_id=_unescape_value(skill_push_id.group(1)) if skill_push_id else None,
        model_slugs=model_slugs,
        obfuscated_gaia_id=(
            _unescape_value(obfuscated_gaia_id.group(1)) if obfuscated_gaia_id else None
        ),
        process_session_base_url=process_session_base,
        upload_base_url=_unescape_value(upload_base.group(1)) if upload_base else None,
        rotation_settings=rotation_settings,
        drive_api_key=(_unescape_value(drive_api_key.group(1)) if drive_api_key else None),
        is_viewer_logged_in=bool(viewer_logged_in and viewer_logged_in.group(1) == "true"),
    )


def _is_gemini_response(response: Response) -> bool:
    """Whether an init response is Gemini's, not the sign-in page it redirects to.

    The sign-in page carries the same init values, so accepting it yields a token that every
    later request answers with 400.
    """
    return urlparse(str(response.url)).hostname == "gemini.google.com"


async def get_access_token(
    base_cookies: dict | Cookies,
    proxy: str | None = None,
    verbose: bool = False,
    impersonate: BrowserTypeLiteral = BROWSER_TYPE,
    verify: bool = True,
    timeout: float | None = None,
    authuser: int = 0,
    use_cache: bool = True,
    live_jar: Cookies | None = None,
) -> InitSession:
    """Send a get request to gemini.google.com for each group of available cookies and return
    the access token on the first successful request.

    Cookie groups are tried offline first, in order of freshness: cached cookies, then user
    provided cookies, then local browser cookies. Only if all of them fail does the client
    fall back to a preflight request against google.com to pick up consent/anonymous cookies,
    which are then used to complete the previous groups (without ever overwriting their
    values) and, as a last resort, to attempt a guest session.

    Returns the underlying AsyncSession that succeeded so the caller can reuse the same
    TLS connection for subsequent requests, along with the name of the cookie group it
    came from.

    Parameters
    ----------
    base_cookies: `dict | curl_cffi.requests.Cookies`
        Initial cookies to try. Can be a dictionary or a Cookies object.
    proxy: `str`, optional
        Proxy URL.
    verbose: `bool`, optional
        If True, log more details.
    impersonate: `BrowserTypeLiteral`, optional
        Allow to customize client, default to BROWSER_TYPE.
    verify: `bool`, optional
        Whether to verify SSL certificates.
    timeout: `float`, optional
        Request timeout for init and preflight requests in seconds.
    authuser: `int`, optional
        Signed-in Google account slot (the ``/u/N`` index); defaults to the default account.
    use_cache: `bool`, optional
        Whether to layer the persisted cookie cache on top of ``base_cookies``.
        Callers sharing a live in-memory cookie jar disable this so an older cache
        file cannot overwrite newer cookies already observed by another client.
    live_jar: `Cookies | None`, optional
        Existing live shared jar used directly for the init request so response
        ``Set-Cookie`` changes commit into it at response-arrival time, matching
        browser profile cookie semantics. If omitted, attempts use cookie copies.

    Returns
    -------
    :class:`InitSession`
        Named tuple of the access token, build label, session id, language, file push id,
        the `AsyncSession`, and the name of the cookie group that produced it.

    Raises
    ------
    `gemini_webapi.AuthError`
        If all candidate cookie groups failed authentication or yielded no valid init tokens.
    `gemini_webapi.TimeoutError`
        If a request timed out during initialization.
    `gemini_webapi.TemporarilyBlockedError`
        If the client's IP is rate-limited (HTTP 429).
    `curl_cffi.requests.exceptions.HTTPError`
        If Google Gemini returned an unexpected 5xx server error.
    `curl_cffi.requests.exceptions.CurlError`
        If a network or transport connection failure occurred.

    """
    if timeout is not None:
        client = SharedCookieSession(
            impersonate=impersonate,
            proxy=proxy,
            allow_redirects=CurlFollow.SAFE,
            http_version=CurlHttpVersion.NONE,
            verify=verify,
            timeout=timeout,
        )
    else:
        client = SharedCookieSession(
            impersonate=impersonate,
            proxy=proxy,
            allow_redirects=CurlFollow.SAFE,
            http_version=CurlHttpVersion.NONE,
            verify=verify,
        )
    if live_jar is not None:
        bind_session_cookies(client, live_jar)

    try:
        # Phase 1: Collect offline cookie groups without touching browser storage yet.
        cookie_jars_to_test: list[tuple[Cookies, str, str | None, str | None]] = []
        tried_sessions: dict[str, set[str]] = {}

        base_jar = _to_jar(base_cookies)
        base_psid = extract_cookie_value(base_jar, COOKIE_1PSID)

        def register(
            jar: Cookies,
            group_name: str,
            psid: str | None,
            pinned_base_psid: str | None = None,
            pinned_cache_key: str | None = None,
        ) -> tuple[Cookies, str, str | None, str | None]:
            entry = (jar, group_name, pinned_base_psid, pinned_cache_key)
            cookie_jars_to_test.append(entry)
            if psid:
                psidts = extract_cookie_value(jar, COOKIE_1PSIDTS) or ""
                tried_sessions.setdefault(psid, set()).add(psidts)
            return entry

        if base_psid:
            cache_file = get_cookies_cache_path(base_psid=base_psid, verbose=verbose)
            if use_cache and cache_file is not None and cache_file.is_file():
                if (jar := _load_cached_jar(cache_file, jar=base_jar, verbose=verbose)) is not None:
                    register(jar, _CACHE_SOURCE, base_psid, pinned_base_psid=base_psid)
            elif verbose and use_cache:
                logger.debug("Skipping loading cached cookies. Cache file not found.")

            if live_jar is not None:
                register(
                    live_jar,
                    _LIVE_JAR_SOURCE,
                    base_psid,
                    pinned_base_psid=base_psid,
                )
            register(
                clone_cookies(base_jar),
                _BASE_COOKIES_SOURCE,
                base_psid,
                pinned_base_psid=base_psid,
            )
        else:
            # Browser-imported cookies use a dedicated stable cache slot instead of
            # identifying the cache from browser cookie values, which can rotate or
            # disappear after the browser logs out and signs in again.
            cache_file = get_cookies_cache_path(cache_key=BROWSER_COOKIE_CACHE_KEY, verbose=verbose)
            base_has_explicit_cookies = bool(_jar_signature(base_jar))
            if (
                use_cache
                and not base_has_explicit_cookies
                and cache_file is not None
                and cache_file.is_file()
            ):
                if (jar := _load_cached_jar(cache_file, verbose=verbose)) is not None:
                    register(
                        jar,
                        _CACHE_BROWSER_SOURCE,
                        extract_cookie_value(jar, COOKIE_1PSID),
                        pinned_cache_key=BROWSER_COOKIE_CACHE_KEY,
                    )
            elif verbose and use_cache and not base_has_explicit_cookies:
                logger.debug("Skipping loading cached cookies. Cache file not found.")
            if live_jar is not None:
                register(
                    live_jar,
                    _LIVE_JAR_SOURCE,
                    extract_cookie_value(live_jar, COOKIE_1PSID),
                    pinned_cache_key=BROWSER_COOKIE_CACHE_KEY,
                )
            if _jar_signature(base_jar):
                register(clone_cookies(base_jar), _BASE_COOKIES_SOURCE, None)
            if verbose and not cookie_jars_to_test:
                logger.debug("Skipping loading base cookies. __Secure-1PSID is not provided.")

        # Phase 2: Try every candidate group as-is, without contacting google.com first
        attempts = 0
        tried_jars: set[frozenset[tuple[str, str]]] = set()

        async def try_jars(jars: list[tuple[Cookies, str, str | None, str | None]]):
            nonlocal attempts
            for jar, group_name, pinned_psid, pinned_cache_key in jars:
                signature = _jar_signature(jar)
                if not signature or signature in tried_jars:
                    continue
                tried_jars.add(signature)

                attempts += 1
                is_live_candidate = live_jar is not None and jar is live_jar
                if is_live_candidate:
                    assert live_jar is not None
                    bind_session_cookies(client, live_jar)
                elif live_jar is not None and client.cookies is live_jar:
                    # Never let a fallback attempt clear the live shared jar.
                    bind_session_cookies(client, Cookies())

                async def _send(
                    target_jar: Cookies = jar, use_live_jar: bool = is_live_candidate
                ) -> Response:
                    if use_live_jar:
                        init_url = with_authuser(str(Endpoint.INIT), authuser)
                        response = await client.get(init_url, headers=Headers.GEMINI.value)
                        if verbose:
                            logger.debug(
                                f"HTTP Request: GET {init_url} [{response.status_code}] "
                                f"(HTTP/{format_http_version(response.http_version)})"
                            )
                        response.raise_for_status()
                        return response
                    return await _send_request(
                        client, target_jar, verbose=verbose, authuser=authuser
                    )

                def _on_retry(
                    e: Exception,
                    attempt: int,
                    delay: float,
                    curr_attempt: int = attempts,
                    curr_group: str = group_name,
                ) -> None:
                    if verbose:
                        logger.warning(
                            f"Transient network error on init attempt ({curr_attempt}) from {curr_group}: {e}. "
                            f"Retrying in {delay:.1f}s ({attempt}/3)..."
                        )

                try:
                    response = await execute_with_retry(
                        _send,
                        max_retries=3,
                        factor=1.5,
                        is_transient=is_transient_network_error,
                        on_retry=_on_retry,
                    )
                    if not _is_gemini_response(response):
                        if verbose:
                            logger.debug(
                                f"Init attempt ({attempts}) from {group_name} was redirected to "
                                f"{response.url} (sign-in page); skipping it."
                            )
                        continue
                    if payload := _extract_payload(response):
                        access_token = payload.access_token
                        # For authenticated candidate groups, require a valid access token.
                        # If no access token was returned (guest page), candidate failed to authenticate.
                        if not access_token and group_name != _GUEST_SOURCE:
                            if verbose:
                                logger.debug(
                                    f"Init attempt ({attempts}) from {group_name} returned no access token (unauthenticated)."
                                )
                            continue
                        if verbose:
                            logger.debug(f"Init attempt ({attempts}) from {group_name} succeeded.")
                        return payload, group_name, pinned_psid, pinned_cache_key
                    if verbose:
                        logger.debug(
                            f"Init attempt ({attempts}) from {group_name} returned no init values."
                        )
                except HTTPError as e:
                    status = e.response.status_code if e.response else None
                    if status == 429:
                        raise TemporarilyBlockedError(
                            "Your IP address has been temporarily flagged or blocked by Google (HTTP 429). "
                            "Please try using a proxy, a different network, or wait for a while before retrying."
                        ) from e
                    if status and status >= 500:
                        if verbose:
                            logger.warning(
                                f"Init attempt ({attempts}) from {group_name} failed due to Google server error (HTTP {status})."
                            )
                        raise
                    if verbose:
                        logger.debug(
                            f"Init attempt ({attempts}) from {group_name} failed (HTTP {status})."
                        )
                except (CurlTimeout, TimeoutError) as e:
                    if verbose:
                        logger.warning(
                            f"Init attempt ({attempts}) from {group_name} timed out: {e}"
                        )
                    raise GeminiTimeoutError(
                        f"Request timed out while connecting to {Endpoint.INIT}: {e}"
                    ) from e
                except (CurlConnectionError, CurlError, OSError) as e:
                    if verbose:
                        logger.warning(
                            f"Init attempt ({attempts}) from {group_name} failed due to network error: {e}"
                        )
                    raise

            return None

        if result := await try_jars(cookie_jars_to_test):
            payload, group_name, pinned_psid, pinned_cache_key = result
            return InitSession(
                **payload._asdict(),
                client=client,
                cookie_source=group_name,
                base_psid=pinned_psid,
                cache_key=pinned_cache_key,
            )

        # Browser cookies are imported lazily only when the cached/default cookies did not
        # produce a usable session. Browser-imported sessions are saved back into the
        # dedicated stable browser cache slot above.
        browser_entries: list[tuple[Cookies, str, str | None, str | None]] = []
        try:
            allow_browser_cookies = bool(base_psid) or not _jar_signature(base_jar)
            if allow_browser_cookies and (
                browser_cookies := load_browser_cookies(domain_name=_DOMAIN_NAME, verbose=verbose)
            ):
                for browser, cookie_list in browser_cookies.items():
                    temp_cookies = {c["name"]: c["value"] for c in cookie_list}
                    secure_1psid = temp_cookies.get(COOKIE_1PSID)
                    if not secure_1psid:
                        continue

                    if base_psid and base_psid != secure_1psid:
                        if verbose:
                            logger.debug(
                                f"Skipping loading local browser cookies from {browser}. "
                                "__Secure-1PSID does not match the one provided."
                            )
                        continue

                    browser_jar = _jar_from_browser_cookies(cookie_list)
                    secure_1psidts = extract_cookie_value(browser_jar, COOKIE_1PSIDTS) or ""
                    if secure_1psidts in tried_sessions.get(secure_1psid, set()):
                        continue

                    if base_psid:
                        entry = register(
                            browser_jar,
                            f"{_BROWSER_SOURCE_PREFIX} ({browser})",
                            secure_1psid,
                            pinned_base_psid=base_psid,
                        )
                    else:
                        entry = register(
                            browser_jar,
                            f"{_BROWSER_SOURCE_PREFIX} ({browser})",
                            secure_1psid,
                            pinned_cache_key=BROWSER_COOKIE_CACHE_KEY,
                        )
                    browser_entries.append(entry)
                    if verbose:
                        logger.debug(f"Prepared essential browser cookies from {browser}.")

            if (
                HAS_BC3
                and not any(group.startswith("Browser") for _, group, _, _ in cookie_jars_to_test)
                and verbose
            ):
                logger.debug(
                    "Skipping loading local browser cookies. Login to gemini.google.com in your browser first."
                )
        except Exception:
            if verbose:
                logger.debug(
                    "Skipping loading local browser cookies (Not available or no permission)."
                )

        if browser_entries and (result := await try_jars(browser_entries)):
            payload, group_name, pinned_psid, pinned_cache_key = result
            return InitSession(
                **payload._asdict(),
                client=client,
                cookie_source=group_name,
                base_psid=pinned_psid,
                cache_key=pinned_cache_key,
            )

        # Phase 3: Fall back to a preflight request for consent/anonymous cookies, then
        # retry the same groups completed with the missing cookies, and finally guest mode
        preflight_cookies = Cookies()
        try:
            # Start from a clean jar, otherwise cookies left over from the failed
            # attempts above would leak into the preflight and guest sessions
            if live_jar is not None and client.cookies is live_jar:
                bind_session_cookies(client, Cookies())
            client.cookies.clear()

            async def _fetch_preflight() -> Cookies:
                res = await client.get(Endpoint.GOOGLE)
                if verbose:
                    logger.debug(
                        f"HTTP Request: GET {Endpoint.GOOGLE} [{res.status_code}] (HTTP/{format_http_version(res.http_version)})"
                    )
                return Cookies(client.cookies) if res.status_code == 200 else Cookies()

            preflight_cookies = await execute_with_retry(
                _fetch_preflight,
                max_retries=3,
                factor=1.5,
                is_transient=is_transient_network_error,
                on_retry=lambda e, attempt, delay: (
                    logger.warning(
                        f"Transient network error on preflight request to google.com: {e}. "
                        f"Retrying in {delay:.1f}s ({attempt}/3)..."
                    )
                    if verbose
                    else None
                ),
            )
        except (CurlTimeout, TimeoutError) as e:
            raise GeminiTimeoutError(
                f"Request timed out while connecting to {Endpoint.GOOGLE}: {e}"
            ) from e
        except (CurlConnectionError, CurlError, OSError) as e:
            if not isinstance(e, HTTPError):
                raise
            logger.warning(f"Preflight request to google.com failed: {e}")
            preflight_cookies = Cookies()
        except Exception as e:
            if not cookie_jars_to_test:
                # Nothing else to fall back on, surface the underlying error
                raise

            logger.warning(f"Preflight request to google.com failed: {e}")
            preflight_cookies = Cookies()

        if _jar_signature(preflight_cookies):
            retries = [
                (
                    _fill_missing(jar, preflight_cookies),
                    f"{group_name} + preflight cookies",
                    pinned_psid,
                    pinned_cache_key,
                )
                for jar, group_name, pinned_psid, pinned_cache_key in cookie_jars_to_test
            ]
            retries.append((Cookies(preflight_cookies), _GUEST_SOURCE, None, None))
            if result := await try_jars(retries):
                payload, group_name, pinned_psid, pinned_cache_key = result
                return InitSession(
                    **payload._asdict(),
                    client=client,
                    cookie_source=group_name,
                    base_psid=pinned_psid,
                    cache_key=pinned_cache_key,
                )

        raise AuthError(
            f"Failed to initialize client after {attempts} attempts. SECURE_1PSIDTS "
            "could get expired frequently, please make sure cookie values are up to date."
        )
    except BaseException:
        with contextlib.suppress(Exception):
            await client.close()
        raise
