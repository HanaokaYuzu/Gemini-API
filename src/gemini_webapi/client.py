import asyncio
import contextlib
import io
import mimetypes
import os
import random
import re
import time
import uuid
from asyncio import Task
from collections.abc import AsyncGenerator, Iterator, Sequence
from datetime import datetime
from html import unescape
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlsplit

import msgspec
from curl_cffi.requests import AsyncSession, BrowserTypeLiteral, Cookies, Response
from curl_cffi.requests.exceptions import ReadTimeout

from .components import ChatMixin, ResearchMixin, SkillMixin
from .constants import (
    ARTIFACTS_RE,
    BROWSER_TYPE,
    CARD_CONTENT_RE,
    COOKIE_1PSID,
    DEFAULT_LANGUAGE,
    DEFAULT_METADATA,
    DEFAULT_PUSH_ID,
    GENERATED_GIF_RE,
    GRPC,
    MODEL_PREFIX_RE,
    AccountStatus,
    Endpoint,
    Field,
    Headers,
    format_http_version,
)
from .exceptions import (
    APIError,
    AuthError,
    GeminiError,
    TimeoutError,
    UsageLimitExceededError,
)
from .types import (
    AvailableModel,
    Candidate,
    ChatHistory,
    Citation,
    DeepResearchDocument,
    DeepResearchPlan,
    GeneratedGif,
    GeneratedImage,
    GeneratedMedia,
    GeneratedVideo,
    ImageOptions,
    MediaTool,
    ModelOutput,
    MusicOptions,
    RPCData,
    Skill,
    TaskGoal,
    TaskProgress,
    VideoOptions,
    WebImage,
)
from .types.thinking import ThinkingLevel, thinking_level_field
from .utils import (
    RotationSettings,
    clear_cookies_cache,
    extract_citations,
    extract_cookie_value,
    extract_deep_research_document,
    extract_deep_research_plan,
    extract_json_from_response,
    get_access_token,
    get_delta_by_fp_len,
    get_nested_value,
    get_rich_content_field,
    logger,
    parse_file_name,
    rotate_1psidts,
    running,
    save_cookies,
    upload_file,
)
from .utils.botguard import BotGuardProvider, impersonated_user_agent
from .utils.media_tools import (
    ResolvedMediaSelection,
    extract_canvas_artifacts,
    resolve_media_selection,
)
from .utils.model_header import (
    CLIENT_CAPABILITIES,
    MODEL_HEADER_BIN_KEY,
    ModelHeaderContext,
    build_client_context_bin,
    build_model_headers,
)
from .utils.process_session import ProcessSessionClient

# Cookies a Cookie header scopes to Gemini itself. Sent to the media download host
# (lh3.google.com), they turn the download into a 403. OSID/__Secure-OSID are host-only;
# COMPASS is scoped to the gemini.google.com subtree.
_GEMINI_COOKIE_DOMAINS = {
    "OSID": "gemini.google.com",
    "__Secure-OSID": "gemini.google.com",
    "COMPASS": ".gemini.google.com",
}

# The /usage page embeds Relay persisted query assets whose query id changes
# with frontend deployments, so resolve it from those assets instead of hardcoding it.
_USAGE_QUERY_NAME_RE = re.compile(r"""name\s*:\s*([`'"])UsagePageQuery\1""")
_USAGE_QUERY_ID_RE = re.compile(r"""(?<![A-Za-z0-9_$])id\s*:\s*([`'"])([A-Za-z0-9+/=_-]{16,})\1""")
_USAGE_JS_ASSET_RE = re.compile(
    r"""(?<![\w-])(?:href|src)\s*=\s*["']([^"']+\.js(?:[?#][^"']*)?)["']""",
    re.IGNORECASE,
)
_USAGE_ASSET_HOST_SUFFIXES = ("google.com", "gstatic.com")
_MODEL_VERSION_PREFIX_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?-")

# Activity state sync (ESY5D [5]) runs on a ~5 minute heartbeat and throttles
# activity-triggered syncs to at most one every 10 seconds.
_ACTIVITY_SYNC_INTERVAL = 300.0
_ACTIVITY_SYNC_MIN_INTERVAL = 10.0
_DEFAULT_REFRESH_INTERVAL = 600.0


def _is_trusted_https_url(url: str, host_suffixes: tuple[str, ...]) -> bool:
    """Whether a URL is HTTPS and its host belongs to one of the given domains."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and any(
        host == suffix or host.endswith(f".{suffix}") for suffix in host_suffixes
    )


_USAGE_QUERY_VARIABLES = {
    "includeUsageLimits": True,
    "g1Request": {
        "entrypoints": [
            "GEMINI_USAGE_SETTINGS_UPGRADE_BANNER",
            "GEMINI_USAGE_SETTINGS_AI_CREDITS_UPSELL_CARD",
            "GEMINI_USAGE_SETTINGS_UPGRADE_AND_CREDITS_BANNER",
        ]
    },
    "workspaceRequest": {
        "recommendationsForSurfaceRequests": [
            {
                "recommendationSurface": {
                    "rpOnramp": "GEMINI_CHAT_USAGE_LIMITS_UPSELL",
                    "version": "1",
                },
                "maxRecommendationCount": 1,
            }
        ]
    },
}
_USAGE_POOL_LABELS = {
    "GXU_FIVE_HOURLY": "current_5h",
    "BOUNDED_CAP_DAILY": "daily_cap",
    "GXU_WEEKLY": "weekly",
}


def _extract_usage_query_signature(text: str) -> str | None:
    """Extract the persisted Relay query id for ``UsagePageQuery``."""
    for name_match in _USAGE_QUERY_NAME_RE.finditer(text):
        start = max(0, name_match.start() - 500)
        end = min(len(text), name_match.end() + 500)
        window = text[start:end]
        name_offset = name_match.start() - start
        closest: tuple[int, str] | None = None
        for id_match in _USAGE_QUERY_ID_RE.finditer(window):
            distance = min(
                abs(id_match.start() - name_offset),
                abs(id_match.end() - name_offset),
            )
            if closest is None or distance < closest[0]:
                closest = (distance, id_match.group(2))
        if closest is not None and closest[0] <= 400:
            return closest[1]
    return None


def _parse_personal_context_disabled(value: Any) -> bool | None:
    """Return whether the account has Personal context disabled, or ``None``.

    The account status profile section reports the toggle as
    ``[title, enabled_help, disabled_help, icon_url, enabled, ...]``.
    Accounts without the toggle omit the section.
    """
    if not isinstance(value, list) or len(value) <= 4:
        return None
    enabled = value[4]
    return not enabled if isinstance(enabled, bool) else None


def _parse_preference_bool(preferences: Any, field_number: int) -> bool:
    """Read a 1-based boolean preference field from the preferences payload."""
    if not isinstance(preferences, list) or not preferences:
        return False
    sparse = preferences[-1] if isinstance(preferences[-1], dict) else None
    values = preferences[:-1] if sparse is not None else preferences
    if sparse is not None:
        for key in (str(field_number), field_number):
            if key in sparse:
                value = sparse[key]
                return value if isinstance(value, bool) else False
    if 1 <= field_number <= len(values):
        value = values[field_number - 1]
        return value if isinstance(value, bool) else False
    return False


def _cookie_domain(name: str) -> str:
    """The domain a cookie from a Cookie header belongs to."""
    return _GEMINI_COOKIE_DOMAINS.get(name, ".google.com")


def _cookie_jar(cookies: Cookies | dict[str, str] | str) -> Cookies:
    """Build a domain-accurate jar from a Cookie header, a mapping, or an existing jar."""
    if isinstance(cookies, Cookies):
        return cookies

    if isinstance(cookies, str):
        pairs = (pair.strip().partition("=") for pair in cookies.split(";"))
    else:
        pairs = ((name, "=", value) for name, value in cookies.items())

    jar = Cookies()
    for name, separator, value in pairs:
        if separator and name:
            jar.set(name, value, domain=_cookie_domain(name), path="/", secure=True)
    return jar


class GeminiClient(ChatMixin, SkillMixin, ResearchMixin):
    """Async requests client interface for gemini.google.com.

    Pass the `Cookie` request header of a signed-in `gemini.google.com` session as `cookies`.
    Since about 2026-11-19 Google no longer accepts a session that carries only
    `__Secure-1PSID` and `__Secure-1PSIDTS`.

    Parameters
    ----------
    cookies: `Cookies | dict | str`, optional
        A complete, domain-accurate cookie jar, a `{name: value}` mapping, or the raw `Cookie`
        request header. The base `__Secure-1PSID` identifies the account's cache entry.
        Omit it to use local browser cookies or run as a guest.
    proxy: `str`, optional
        Proxy URL.
    kwargs: `dict`, optional
        Additional arguments which will be passed to the http client.
        Refer to `curl_cffi.requests.AsyncSession` for more information.

    Raises
    ------
    `ValueError`
        If `browser-cookie3` is installed but cookies for google.com are not found in your local browser storage.

    """

    __slots__ = [
        "_abuse_status",
        "_auto_model_selection_enabled",
        "_base_psid",
        "_botguard",
        "_botguard_warmup_task",
        "_cache_key",
        "_cookie_snapshot",
        "_cookie_source",
        "_cookies",
        "_extra_quota",
        "_initializing",
        "_lock",
        "_memory_options_enabled",
        "_model_registry",
        "_model_slugs",
        "_personal_context_disabled",
        "_process_session",
        "_ps_lock",
        "_recent_chats",  # From ChatMixin
        "_reqid",
        "_running",
        "_sessionid",
        "_skills",  # From SkillMixin
        "_usage_info",
        "_usage_query_signature",
        "access_token",
        "account_status",
        "activity_task",
        "api_key",
        "authuser",
        "auto_close",
        "auto_refresh",
        "build_label",
        "client",
        "client_pctx",
        "close_delay",
        "close_task",
        "impersonate",
        "kwargs",
        "language",
        "last_activity_time",
        "obfuscated_gaia_id",
        "process_session_base_url",
        "proxy",
        "push_id",
        "refresh_task",
        "rotation_settings",
        "server_token",
        "session_id",
        "skill_push_id",
        "timeout",
        "timezone",
        "upload_base_url",
        "verbose",
        "watchdog_timeout",
    ]

    def __init__(
        self,
        cookies: Cookies | dict[str, str] | str | None = None,
        proxy: str | None = None,
        authuser: int = 0,
        timezone: str = "UTC",
        **kwargs,
    ):
        """Initialize the client.

        Parameters
        ----------
        cookies: `Cookies | dict | str`, optional
            A complete, domain-accurate cookie jar, a `{name: value}` mapping, or the raw
            `Cookie` request header. The base `__Secure-1PSID` identifies the account's
            cache entry. Omit it to use local browser cookies or run as a guest.
        proxy: `str`, optional
            Proxy URL.
        kwargs: `dict`, optional
            Additional arguments passed to the HTTP client.

        """
        super().__init__()
        self.proxy = proxy
        self.client: AsyncSession | None = None
        self.access_token: str | None = None
        self.server_token: str | None = None
        self.api_key: str | None = None
        self.client_pctx: str | None = None
        self.skill_push_id: str | None = None
        self.obfuscated_gaia_id: str | None = None
        self.process_session_base_url: str | None = None
        self.upload_base_url: str | None = None
        self.rotation_settings: RotationSettings | None = None
        self.build_label: str | None = None
        self.session_id: str | None = None
        self.language: str = DEFAULT_LANGUAGE
        self.push_id: str = DEFAULT_PUSH_ID
        self.timezone: str = timezone or "UTC"
        self.authuser: int = authuser
        self.account_status: AccountStatus = AccountStatus.AVAILABLE
        self.timeout: float = 450
        self.auto_close: bool = False
        self.close_delay: float = 450
        self.close_task: Task | None = None
        self.auto_refresh: bool = True
        self.refresh_task: Task | None = None
        self.watchdog_timeout: float = 120  # seconds before declaring a zombie stream
        self.impersonate: BrowserTypeLiteral = BROWSER_TYPE
        self.verbose: bool = False
        self._abuse_status: dict | None = None
        self.last_activity_time: float = 0
        self.activity_task: Task | None = None
        self._running: bool = False
        self._initializing: bool = False
        self._cookies = Cookies()
        self._cookie_snapshot: dict[str, str] = {}
        self._cookie_source: str = ""
        self._sessionid: str = str(uuid.uuid4()).upper()
        self._reqid: int = random.randint(10000, 99999)
        self._model_registry: dict[str, AvailableModel] = {}
        self._model_slugs: list[str] = []
        self._personal_context_disabled: bool | None = None
        self._memory_options_enabled = False
        self._auto_model_selection_enabled = False
        self._process_session: ProcessSessionClient | None = None
        self._botguard: BotGuardProvider | None = None
        self._botguard_warmup_task: Task | None = None
        self._ps_lock = asyncio.Lock()
        self._lock = asyncio.Lock()
        self._extra_quota: dict[str, Any] | None = None
        self._usage_info: dict[str, Any] | None = None
        self._usage_query_signature: str | None = None
        self.kwargs = kwargs
        self._base_psid: str | None = None
        self._cache_key: str | None = None

        if cookies:
            self.cookies = cookies

    @property
    def extra_quota(self) -> dict[str, Any] | None:
        """Get the additional-feature quota state returned by ``CHECK_QUOTA``."""
        return self._extra_quota

    @property
    def usage_info(self) -> dict[str, Any] | None:
        """Get cached usage limits fetched by :meth:`fetch_usage_info`."""
        return self._usage_info

    @property
    def abuse_status(self) -> dict | None:
        """Get the current account abuse status and flags."""
        return self._abuse_status

    @property
    def _live_client(self) -> AsyncSession:
        """Returns the underlying http session, which only exists while the client is running.

        Raises
        ------
        `gemini_webapi.APIError`
            If the client is not initialized.

        """
        if self.client is None:
            raise APIError(
                "Invalid request: client is not initialized. Call `GeminiClient.init()` first."
            )

        return self.client

    @property
    def cookies(self) -> Cookies:
        """Returns the cookies used for the current session."""
        return self.client.cookies if self.client else self._cookies

    @cookies.setter
    def cookies(self, value: Cookies | dict[str, str] | str):
        """Replace the cookies and the cache identity used for this session."""
        jar = _cookie_jar(value)
        if jar is value:
            jar = Cookies(jar)
        self._cookies = jar
        self._base_psid = extract_cookie_value(jar, COOKIE_1PSID)
        self._cache_key = None
        if self.client:
            self.client.cookies.clear()
            self.client.cookies.update(jar)
        # An explicit replacement starts a new baseline; closing should persist it.
        self._cookie_snapshot = {}

    async def init(
        self,
        timeout: float = 450,
        auto_close: bool = False,
        close_delay: float = 450,
        auto_refresh: bool = True,
        watchdog_timeout: float = 120,
        impersonate: BrowserTypeLiteral = BROWSER_TYPE,
        verbose: bool = False,
        language: str | None = None,
        timezone: str | None = None,
        authuser: int | None = None,
    ) -> None:
        """Get SNlM0e value as access token. Without this token posting will fail with 400 bad request.

        Parameters
        ----------
        timeout: `float`, optional
            Request timeout of the client in seconds. Used to limit the max waiting time when sending a request.
        auto_close: `bool`, optional
            If `True`, the client will close connections and clear resource usage after a certain period
            of inactivity. Useful for always-on services.
        close_delay: `float`, optional
            Time to wait before auto-closing the client in seconds. Effective only if `auto_close` is `True`.
        auto_refresh: `bool`, optional
            If `True`, will schedule tasks to automatically refresh cookies and tokens and maintain connection.
        watchdog_timeout: `float`, optional
            Timeout in seconds for shadow retry watchdog. If no data receives from stream but connection is active,
            client will retry automatically after this duration.
        impersonate: `BrowserTypeLiteral`, optional
            Allow to customize client, default to `BROWSER_TYPE`.
            Firefox usually gets a "Stream suspended" error.
        verbose: `bool`, optional
            If `True`, will print more infomation in logs.
        language: `str`, optional
            Override the account's language, which Gemini uses to name models and to answer.
            A signed-in full cookie set makes Gemini answer in the account's language, so
            `"en"` keeps model names stable for callers that address them in English.

        """
        async with self._lock:
            if self._running:
                return

            self._initializing = True
            try:
                self.verbose = verbose
                self.watchdog_timeout = watchdog_timeout
                self.impersonate = impersonate
                init_session = await get_access_token(
                    base_cookies=self.cookies,
                    proxy=self.proxy,
                    verbose=self.verbose,
                    impersonate=impersonate,
                    verify=self.kwargs.get("verify", True),
                    timeout=timeout,
                )

                init_session.client.timeout = timeout
                self.client = init_session.client
                self._cookie_source = init_session.cookie_source
                self._cookies.update(self.client.cookies)
                if not self._base_psid:
                    self._base_psid = init_session.base_psid
                if init_session.cache_key:
                    self._cache_key = init_session.cache_key
                self.access_token = init_session.access_token
                self.server_token = init_session.server_token
                self.api_key = init_session.api_key
                self.client_pctx = init_session.client_pctx
                self.skill_push_id = init_session.skill_push_id
                self.obfuscated_gaia_id = init_session.obfuscated_gaia_id
                self.process_session_base_url = init_session.process_session_base_url
                self.upload_base_url = init_session.upload_base_url
                self.rotation_settings = init_session.rotation_settings
                self.build_label = init_session.build_label
                self.session_id = init_session.session_id
                self._model_slugs = list(init_session.model_slugs)
                self.language = language or init_session.language or DEFAULT_LANGUAGE
                self.push_id = init_session.push_id or DEFAULT_PUSH_ID
                if timezone:
                    self.timezone = timezone
                if authuser is not None:
                    self.authuser = authuser
                self._sessionid = str(uuid.uuid4()).upper()
                self._reqid = random.randint(10000, 99999)
                self._personal_context_disabled = None
                self._memory_options_enabled = False
                self._auto_model_selection_enabled = False
                self._process_session = None
                self._usage_query_signature = None
                self._botguard_warmup_task = None

                botguard_warmup = self._start_botguard_warmup()

                self.timeout = timeout
                self.auto_close = auto_close
                self.close_delay = close_delay
                if self.auto_close:
                    await self.reset_close_task()

                self.auto_refresh = auto_refresh

                await self._init_rpc()
                if botguard_warmup is not None:
                    await botguard_warmup
                self._cookie_snapshot = self._google_cookie_values()
                self._running = True

                if self.refresh_task:
                    self.refresh_task.cancel()
                    self.refresh_task = None

                if self.auto_refresh and self._check_account_status():
                    self.refresh_task = asyncio.create_task(self.start_auto_refresh())

                if self.activity_task:
                    self.activity_task.cancel()
                    self.activity_task = None

                if self.auto_refresh and self._check_account_status():
                    self.activity_task = asyncio.create_task(self.start_activity_watchdog())

                logger.success("Gemini client initialized successfully.")
            except Exception as exc:
                if isinstance(exc, AuthError):
                    self._mark_unauthenticated()
                self._running = False
                await self.close()
                raise
            finally:
                self._initializing = False

    async def close(self, delay: float = 0) -> None:
        """Close the client and save cookies.

        Parameters
        ----------
        delay: `float`, optional
            Time to wait before closing the client in seconds.

        """
        if delay:
            await asyncio.sleep(delay)
            logger.debug(
                f"Auto-close option "
                f"[{'enabled' if self.auto_close else 'disabled'}] "
                f"triggered client closing."
            )

        was_running = self._running
        self._running = False

        if self.close_task:
            self.close_task.cancel()
            self.close_task = None

        if self.refresh_task:
            self.refresh_task.cancel()
            self.refresh_task = None

        if self.activity_task:
            self.activity_task.cancel()
            self.activity_task = None

        await self._close_botguard()
        if self.client:
            if self._process_session:
                try:
                    await self._process_session.close()
                finally:
                    self._process_session = None
            self._cookies.update(self.client.cookies)
            await self.client.close()
            self.client = None

        # Only save cookies if the client was running and successfully initialized.
        # When init() fails (e.g. network/DNS error), self._cookies only contains uninitialized
        # or initial base cookies, which must never overwrite existing valid cache files.
        if not was_running:
            return

        # Cached cookies are tried ahead of the ones the caller supplies, so caching an
        # unauthenticated session would restore an entry just cleared as stale, or create
        # the very entry that shadows real credentials on the next run.
        if self.account_status == AccountStatus.UNAUTHENTICATED:
            logger.debug("Skipping cookie cache write: the session is not authenticated.")
            return

        current_psid = extract_cookie_value(self._cookies, COOKIE_1PSID)
        if not self._base_psid and not self._cache_key and not current_psid:
            logger.debug("Skipping cookie cache write: cache identity not found.")
            return

        try:
            await asyncio.to_thread(
                save_cookies,
                self._cookies,
                base_psid=self._base_psid,
                verbose=self.verbose,
                cache_key=self._cache_key,
                previous=self._cookie_snapshot,
            )
        except OSError as e:
            logger.warning(f"Failed to save cookies to cache file: {e}")

    async def reset_close_task(self) -> None:
        """Reset the timer for closing the client when a new request is made."""
        if self.close_task:
            self.close_task.cancel()
            self.close_task = None

        self.close_task = asyncio.create_task(self.close(self.close_delay))

    async def start_activity_watchdog(self) -> None:
        """Start the background task to ensure periodic activity heartbeat calls."""
        while self._running:
            while self._running:
                elapsed = time.time() - self.last_activity_time
                remaining = _ACTIVITY_SYNC_INTERVAL - elapsed
                if remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, 1))

            if not self._running:
                break

            if not self._check_account_status():
                logger.warning(
                    f"Stopping the activity watchdog. Account status: {self.account_status.name} - {self.account_status.description}"
                )
                self.activity_task = None
                break

            try:
                logger.debug(
                    f"Heartbeat triggered. Time since last activity: {int(time.time() - self.last_activity_time)}s"
                )
                await self._sync_activity()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Unexpected error in activity watchdog: {e}")

    async def start_auto_refresh(self) -> None:
        """Refresh cookies on the web app schedule: immediate, 0-1s jitter, backoff on failure."""
        interval = _DEFAULT_REFRESH_INTERVAL
        delay = random.uniform(0, 1)

        while self._running:
            await asyncio.sleep(delay)

            if not self._running:
                break

            if not self._check_account_status():
                logger.warning(
                    f"Stopping the auto-refresh cookies. Account status: {self.account_status.name} - {self.account_status.description}"
                )
                self.refresh_task = None
                break

            try:
                async with self._lock:
                    # Refresh all cookies in the background to keep the session alive.
                    new_1psidts, server_interval = await rotate_1psidts(
                        self._live_client,
                        base_psid=self._base_psid,
                        verbose=self.verbose,
                        cache_key=self._cache_key,
                        rotation_settings=self.rotation_settings,
                        defer_if_unscheduled=True,
                    )

                interval = (
                    server_interval if server_interval is not None else _DEFAULT_REFRESH_INTERVAL
                )

                if not new_1psidts:
                    logger.warning(
                        "Rotation response did not contain a __Secure-1PSIDTS. "
                        "The current cookies may have been invalidated by the server. "
                        "Retrying in next interval."
                    )
            except asyncio.CancelledError:
                raise
            except AuthError:
                self._mark_unauthenticated()
                logger.warning(
                    "AuthError: Failed to refresh cookies. "
                    "The current cookies may have been invalidated by the server. "
                    "Retrying in next interval."
                )
            except Exception as e:
                interval = max(60, interval * 2)
                logger.warning(
                    f"Unexpected error while refreshing cookies: {e}. Retrying in {interval:g}s."
                )

            delay = interval + random.uniform(0, 1)

    def _parse_rpc_results(self, response_text: str, target_id: str) -> Iterator[Any]:
        """Extract parts from a batch response and yield only those matching the target RPC ID."""
        try:
            response_json = extract_json_from_response(response_text)
            for part in response_json:
                if get_nested_value(part, [1]) != target_id:
                    continue

                # Check for server-side rejection (e.g., code 7 for permission denied)
                reject_code = get_nested_value(part, [5, 0])
                if reject_code == 7:
                    self.account_status = AccountStatus.UNAUTHENTICATED
                    logger.warning(
                        f"RPC request {target_id} failed: Permission denied or unauthenticated."
                    )
                    break

                part_body_str = get_nested_value(part, [2])
                if not part_body_str:
                    continue

                try:
                    yield msgspec.json.decode(part_body_str)
                except (msgspec.DecodeError, TypeError):
                    continue
        except Exception as e:
            if self.verbose:
                logger.debug(f"Failed to extract JSON from response: {e}")

    async def _init_rpc(self) -> None:
        """Send the initial RPC calls used during client initialization."""
        # Request preferences before user status, then send the activity
        # heartbeat, recent chats, feature quota, and abuse state.
        await self._fetch_preferences()
        await self._fetch_user_status()
        await self._sync_activity()
        await self._fetch_recent_chats()
        await self._fetch_extra_quota()
        await self._fetch_abuse_status()

    async def _fetch_user_status(self) -> None:
        """Fetch user status and parse available models dynamically from the Gemini API.

        Builds :class:`AvailableModel` instances from the RPC response so that
        model headers are always up-to-date without hardcoded values.
        """
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_USER_STATUS,
                    payload="[1]",
                )
            ]
        )

        for part_body in self._parse_rpc_results(response.text, GRPC.GET_USER_STATUS):
            status_code = get_nested_value(part_body, [14])
            self.account_status = AccountStatus.from_status_code(status_code)
            self._personal_context_disabled = _parse_personal_context_disabled(
                get_nested_value(part_body, [21])
            )

            if self.account_status == AccountStatus.AVAILABLE:
                if self.verbose:
                    logger.info(
                        f"Account status: {self.account_status.name} - {self.account_status.description}"
                    )
            else:
                logger.warning(
                    f"Account status: {self.account_status.name} - {self.account_status.description}"
                )
                if (
                    self.account_status == AccountStatus.UNAUTHENTICATED
                    and self._cookie_source.startswith("Cache")
                ):
                    # A stale cache entry would shadow working credentials on every later
                    # run, since cached cookies are tried first and are accepted as soon as
                    # they yield a token - which an unauthenticated session also does. Only
                    # the cache is dropped, and only when it produced this session: it also
                    # holds rotated cookies, often the freshest credentials the client has.
                    logger.warning(
                        "Session is unauthenticated with cached cookies (running in guest mode). "
                        "The cached cookies may have expired or been revoked. Please check your cookies."
                    )
                    clear_cookies_cache(
                        self.cookies,
                        base_psid=self._base_psid,
                        verbose=self.verbose,
                        cache_key=self._cache_key,
                    )
                if self.account_status in [
                    AccountStatus.LOCATION_REJECTED,
                    AccountStatus.ACCOUNT_REJECTED,
                    AccountStatus.ACCESS_TEMPORARILY_UNAVAILABLE,
                    AccountStatus.ACCOUNT_REJECTED_BY_GUARDIAN,
                    AccountStatus.GUARDIAN_APPROVAL_REQUIRED,
                ]:
                    logger.warning(
                        f"Hard block detected ({self.account_status.name}). Skipping model discovery."
                    )
                    continue

            models_list = get_nested_value(part_body, [15])
            if isinstance(models_list, list):
                tier_flags = get_nested_value(part_body, [16], [])
                tier_flags = tier_flags if isinstance(tier_flags, list) else []
                capability_flags = get_nested_value(part_body, [17], [])
                capability_flags = capability_flags if isinstance(capability_flags, list) else []
                capacity, capacity_field = AvailableModel.compute_capacity(
                    tier_flags, capability_flags
                )

                unauth = self.account_status == AccountStatus.UNAUTHENTICATED
                parsed_any = False
                for model_data in models_list:
                    if not isinstance(model_data, list):
                        continue
                    provisional = AvailableModel.from_rpc(
                        model_data,
                        capacity=capacity,
                        capacity_field=capacity_field,
                        # Guest sessions may only use the default model, listed first
                        unavailable=unauth and parsed_any,
                    )
                    if provisional is None:
                        continue
                    slug = self._match_model_slug(provisional)
                    model = (
                        AvailableModel.from_rpc(
                            model_data,
                            capacity=capacity,
                            capacity_field=capacity_field,
                            unavailable=unauth and parsed_any,
                            slug=slug,
                        )
                        if slug
                        else provisional
                    )
                    if model is not None:
                        self._model_registry[model.model_id] = model
                        parsed_any = True

                return

    async def _fetch_abuse_status(self) -> None:
        """Check for account abuse markers and signals."""
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_ABUSE_STATUS,
                    payload="[]",
                )
            ]
        )

        for part_body in self._parse_rpc_results(response.text, GRPC.GET_ABUSE_STATUS):
            abuse_info = get_nested_value(part_body, [1])

            if not abuse_info:
                self._abuse_status = {
                    "is_clean": True,
                    "status_code": None,
                    "signal": None,
                }
                logger.info("Account abuse status: Clean (No flags detected).")
                continue

            raw_status = get_nested_value(abuse_info, [1])
            signal = get_nested_value(abuse_info, [3, 1])

            status_code = int(raw_status) // 1_000_000 if raw_status is not None else None

            self._abuse_status = {
                "is_clean": False,
                "status_code": status_code,
                "signal": signal,
            }

            logger.warning(
                f"Potential account restriction or abnormal status detected: {self._abuse_status}"
            )

    async def _fetch_extra_quota(self) -> None:
        """Check additional feature quotas and capability caps.

        Note: This method does not pre-verify account status with _check_account_status
        and relies on internal rejection code handling (e.g., code 7).
        """
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.CHECK_QUOTA,
                    payload="[]",
                )
            ]
        )

        for part_body in self._parse_rpc_results(response.text, GRPC.CHECK_QUOTA):
            is_blocked = get_nested_value(part_body, [0])
            usage_level = get_nested_value(part_body, [1])
            reset_ts = get_nested_value(part_body, [2, 0])

            self._extra_quota = {
                "is_blocked": is_blocked,
                "usage_percentage": usage_level * 100
                if isinstance(usage_level, (int, float))
                else None,
                "reset_time": reset_ts,
            }

            if is_blocked:
                reset_str = (
                    f" (Resets: {datetime.fromtimestamp(reset_ts).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')})"
                    if reset_ts
                    else ""
                )
                logger.error(f"Extra feature quota exceeded: Hard block detected.{reset_str}")
            elif isinstance(usage_level, (int, float)):
                usage_pc = usage_level * 100
                reset_str = (
                    f" (Resets: {datetime.fromtimestamp(reset_ts).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')})"
                    if reset_ts
                    else ""
                )
                if usage_pc >= 90:
                    logger.warning(
                        f"Extra feature quota critical: Usage is at {usage_pc:.1f}%.{reset_str}"
                    )
                elif usage_pc >= 75:
                    logger.warning(
                        f"Extra feature quota warning: Usage is at {usage_pc:.1f}%.{reset_str}"
                    )

            if self.verbose:
                logger.info(f"Extra quota check: Blocked={is_blocked}, UsageLevel={usage_level}")

    async def _resolve_usage_query_signature(self, *, refresh: bool = False) -> str:
        """Resolve the persisted ``UsagePageQuery`` id from /usage assets."""
        if self._usage_query_signature and not refresh:
            return self._usage_query_signature

        page = await self._live_client.get(Endpoint.USAGE_PAGE)
        if page.status_code != 200:
            if page.status_code == 401:
                self._mark_unauthenticated()
                raise AuthError(
                    f"Failed to resolve usage query signature. "
                    f"GET /usage returned status: {page.status_code}"
                )
            raise APIError(
                f"Failed to resolve usage query signature. "
                f"GET /usage returned status: {page.status_code}",
                status_code=page.status_code,
                response=page,
            )

        signature = _extract_usage_query_signature(page.text)
        if not signature:
            asset_urls: list[str] = []
            seen: set[str] = set()
            for match in _USAGE_JS_ASSET_RE.finditer(page.text):
                raw_url = unescape(match.group(1))
                url = urljoin(str(Endpoint.USAGE_PAGE), raw_url)
                if not _is_trusted_https_url(url, _USAGE_ASSET_HOST_SUFFIXES):
                    if self.verbose:
                        logger.debug(f"Ignoring untrusted usage asset URL: {raw_url}")
                    continue
                if url in seen:
                    continue
                seen.add(url)
                asset_urls.append(url)
            asset_urls.sort(key=lambda url: 0 if "UsagePageSurface" in url else 1)
            for url in asset_urls:
                asset = await self._live_client.get(url)
                if asset.status_code != 200:
                    continue
                signature = _extract_usage_query_signature(asset.text)
                if signature:
                    break

        if not signature:
            raise APIError("Failed to resolve usage query signature from the live /usage page.")
        self._usage_query_signature = signature
        return signature

    async def fetch_usage_info(self) -> dict[str, Any]:
        """Fetch usage limits from the Gemini usage GraphQL endpoint.

        This mirrors the request made by the ``/usage`` page rather than the
        removed batch-execute usage RPCs. The result is cached and also
        available through :attr:`usage_info`.
        """
        self._check_account_status(raise_error=True)
        variables = msgspec.json.encode(_USAGE_QUERY_VARIABLES).decode("utf-8")
        headers = {
            "Accept": "application/json",
            "Sec-Fetch-Mode": "cors",
            **Headers.REFERER.value,
            MODEL_HEADER_BIN_KEY: build_client_context_bin(
                self._model_header_context(),
                session_uuid=self._sessionid,
            ),
        }
        candidates: list[dict[str, Any]] = []

        def collect_usage_info(node: Any) -> None:
            if isinstance(node, dict):
                info = node.get("getUsageInfo")
                if isinstance(info, dict) and ("pools" in info or "subscriptionTier" in info):
                    candidates.append(info)
                for value in node.values():
                    collect_usage_info(value)
            elif isinstance(node, list):
                for item in node:
                    collect_usage_info(item)

        for attempt in range(2):
            signature = await self._resolve_usage_query_signature()
            response = await self._live_client.get(
                Endpoint.GRAPHQL_USAGE,
                params={
                    "query_signature": signature,
                    "variables": variables,
                },
                headers=headers,
            )
            if response.status_code != 200:
                if response.status_code == 401:
                    self._mark_unauthenticated()
                    raise AuthError(f"Failed to fetch usage info. Status: {response.status_code}")
                if attempt == 0:
                    await self._resolve_usage_query_signature(refresh=True)
                    continue
                raise APIError(
                    f"Failed to fetch usage info. Status: {response.status_code}",
                    status_code=response.status_code,
                    response=response,
                )
            try:
                payload = msgspec.json.decode(response.text)
            except msgspec.DecodeError as exc:
                raise APIError("Failed to fetch usage info. Invalid response JSON.") from exc

            candidates = []
            collect_usage_info(payload)
            if candidates:
                break
            if attempt == 0:
                await self._resolve_usage_query_signature(refresh=True)
                continue
            raise APIError("Failed to fetch usage info. Unexpected response structure.")

        # The GraphQL response splits usage windows and credit balances into
        # separate deferred getUsageInfo objects (credit data lives in the
        # if_extra_usage_enabled fragment). Merge every fragment instead of
        # selecting a single object.
        raw_info: dict[str, Any] = {}
        merged_pools: dict[str, dict[str, Any]] = {}
        pool_order: list[str] = []
        for info in candidates:
            for key, value in info.items():
                if key != "pools" and value is not None:
                    raw_info[key] = value
            raw_pools = info.get("pools")
            if not isinstance(raw_pools, list):
                continue
            for index, pool in enumerate(raw_pools):
                if not isinstance(pool, dict):
                    continue
                pool_type = pool.get("poolType")
                pool_key = (
                    str(pool_type) if pool_type is not None else f"__pool_{len(pool_order)}_{index}"
                )
                if pool_key not in merged_pools:
                    merged_pools[pool_key] = {}
                    pool_order.append(pool_key)
                merged_pool = merged_pools[pool_key]
                for field, value in pool.items():
                    if value is not None:
                        merged_pool[field] = value
        raw_info["pools"] = [merged_pools[pool_key] for pool_key in pool_order]

        pools: list[dict[str, Any]] = []
        for pool in raw_info.get("pools") or []:
            if not isinstance(pool, dict):
                continue
            pool_type = pool.get("poolType")
            percentage_used = pool.get("percentageUsed")
            raw_gxu = pool.get("gxu")
            gxu = raw_gxu if isinstance(raw_gxu, dict) else {}
            pools.append(
                {
                    "pool_type": pool_type,
                    "window": _USAGE_POOL_LABELS.get(str(pool_type), pool_type),
                    "percentage_used": percentage_used,
                    "usage_percentage": round(percentage_used * 100)
                    if isinstance(percentage_used, (int, float))
                    else None,
                    "remaining_credits": pool.get("remainingCredits"),
                    "window_refreshes_at": gxu.get("windowRefreshesAt"),
                }
            )
        usage_info = {
            "subscription_tier": raw_info.get("subscriptionTier"),
            "use_overage_ai_credits": raw_info.get("useOverageAiCredits"),
            "advanced_settings": raw_info.get("advancedSettings"),
            "pools": pools,
        }
        self._usage_info = usage_info
        return usage_info

    async def _fetch_preferences(self) -> None:
        """Fetch user preferences and data context flags."""
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.READ_USER_PREFERENCES,
                    payload=(
                        "[null,[2,3,7,8,9,10,11,16,18,19,20,23,24,25,26,27,28,29,31,32,33,"
                        "34,35,37,39,40,41,42,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,"
                        "59,60,61,62,64,65,66,67,68,70,72,77,78,79,87,89,91,92,93,94,96,97,"
                        "99,100,101,102,103,104,105,106,108,109,110,111,112,113,114,115,116,"
                        "117,118,119,121,122,123,124,126,127,128,129,130,131,132,133,136,"
                        "137,138,139,140,141,145,146,147,148,152,154,155,158,160,161,162,"
                        "163,165,166,171,174,175,176,177,178,179,180,181,182,183,184,185,"
                        "187,188,189,191,192,193,194,195,197,198,199,200,201,202,203,204,"
                        "205,206,207,210,211,215,217,221,222,223,228,232,233,234,235,236,"
                        "238,239,244,245,247,248,249,250,251,252,254,255,256,257,259,260,"
                        "261,265,266,270,272,280,287,291,293,296,297,301,303,312,315,316,"
                        "317,318,319,320,324,348]]"
                    ),
                )
            ]
        )
        for part_body in self._parse_rpc_results(response.text, GRPC.READ_USER_PREFERENCES):
            preferences = get_nested_value(part_body, [0])
            if isinstance(preferences, list):
                self._memory_options_enabled = _parse_preference_bool(preferences, 25)
                self._auto_model_selection_enabled = _parse_preference_bool(preferences, 261)
                break

    async def _sync_activity(self) -> None:
        """Sync user activity status and maintain session heartbeat."""
        now = time.time()
        if self.last_activity_time and now - self.last_activity_time < _ACTIVITY_SYNC_MIN_INTERVAL:
            return

        if not self._check_account_status():
            return

        self.last_activity_time = now
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.READ_USER_PREFERENCES,
                    payload="[null,[5]]",
                )
            ]
        )
        # The heartbeat's answer was ignored, so a refused one left a dead session looking
        # available. Read it, as a refused answer to any other request already is.
        list(self._parse_rpc_results(response.text, GRPC.READ_USER_PREFERENCES))

    def list_models(self) -> list[AvailableModel] | None:
        """List all available models for the current account.
        Model list is only available after GeminiClient.init() is successfully called.

        Returns
        -------
        `list[gemini_webapi.types.AvailableModel] | None`
            List of models with their name and description.
            Returns `None` if the client holds no session cache.

        """
        return list(self._model_registry.values()) if self._model_registry else None

    def resolve_model(self, name: str) -> AvailableModel:
        """Resolve a model name, alias, display name or hex id against this client's registry.

        Parameters
        ----------
        name: `str`
            Model name, alias, display name or `model_id` to look up.

        Returns
        -------
        `gemini_webapi.types.AvailableModel`
            The matching model this account discovered at initialization.

        Raises
        ------
        `ValueError`
            If the name matches no discovered model.

        """
        return self._resolve_model_by_name(name)

    def _resolve_model_by_name(self, name: str) -> AvailableModel:
        """Resolve a model name against the models this account discovered."""
        if name in self._model_registry:
            return self._model_registry[name]

        target = name.lower().strip()

        # 1st priority: Exact match on model_id, model_name, or display_name
        for m in self._model_registry.values():
            if (
                m.model_name.lower() == target
                or m.display_name.lower() == target
                or m.model_id.lower() == target
            ):
                return m

        # 2nd priority: Alias match
        for m in self._model_registry.values():
            if target in m.aliases:
                return m

        # 3rd priority: Version-agnostic normalized match against dynamic registry
        norm_target = MODEL_PREFIX_RE.sub("", target).replace("_", "-")
        for m in self._model_registry.values():
            norm_model = MODEL_PREFIX_RE.sub("", m.model_name.lower()).replace("_", "-")
            if norm_target == norm_model or norm_target in norm_model.split("-"):
                return m

        available_names = [m.model_name for m in self._model_registry.values()]
        raise ValueError(
            f"Unknown model name: '{name}'. Available registered models: "
            f"{', '.join(available_names) if available_names else 'None (call client.init() first)'}"
        )

    def _default_model(self) -> AvailableModel | None:
        """Return the first usable model this account discovered."""
        for model in self._model_registry.values():
            if model.is_available:
                return model
        return next(iter(self._model_registry.values()), None)

    def _task_model(self) -> AvailableModel | None:
        """Return the model used for Tasks (Hydrogen / fast)."""
        for model in self._model_registry.values():
            if not model.is_available:
                continue
            names = f"{model.model_name} {model.display_name}".lower()
            if model.mode_category == 1 or "hydrogen" in names:
                return model
        return self._default_model()

    def _match_model_slug(self, model: AvailableModel) -> str:
        """Match a discovered model to one of the web client's ``gemini-*`` slugs."""
        words = {
            *model.display_name.lower().replace("-", " ").split(),
            *model.model_name.lower().replace("-", " ").split(),
        }
        for alias in model.aliases:
            words.update(alias.lower().replace("-", " ").split())
        for slug in self._model_slugs:
            normalized = f"gemini-{MODEL_PREFIX_RE.sub('', slug.strip().lower())}"
            short = normalized.rsplit("-", 1)[-1]
            if short and short in words:
                return normalized

        # Slugs are stable, predictable names (``gemini-neon``, ``gemini-carbon``).
        # Derive one when the bootstrap page did not list the model, which is common
        # for models added after the page was built.
        for candidate in (model.model_name, model.display_name, *model.aliases):
            short = candidate.strip().lower()
            short = short.removeprefix("gemini-")
            short = _MODEL_VERSION_PREFIX_RE.sub("", short)
            if short.isascii() and short.replace("-", "").isalpha():
                return f"gemini-{short}"
        return ""

    def _model_header_context(
        self,
        model: AvailableModel | None = None,
        *,
        thinking: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
    ) -> ModelHeaderContext:
        """Build the model-selector context for batchexecute and GraphQL RPCs."""
        selected = model or self._default_model()
        capability_ids = (
            selected.capability_ids
            if selected is not None and selected.capability_ids
            else list(CLIENT_CAPABILITIES)
        )
        return ModelHeaderContext(
            model_id=selected.model_id if selected is not None else "",
            model_number=selected.model_number if selected is not None else 6,
            capacity=selected.capacity if selected is not None else 1,
            capacity_field=selected.capacity_field if selected is not None else 12,
            thinking=thinking or (selected.thinking if selected is not None else False),
            thinking_level=thinking_level_field(thinking_level),
            language=self.language,
            build_label=self.build_label,
            session_uuid=self._sessionid,
            timezone=self.timezone,
            capability_ids=capability_ids,
            slug=selected.slug if selected is not None and selected.slug else None,
        )

    def _ensure_process_session(self) -> ProcessSessionClient:
        """Return the WebChannel client, creating it lazily."""
        if self._process_session is None:
            self._process_session = ProcessSessionClient(
                self._live_client,
                language=self.language,
                build_label=self.build_label,
                server_token=self.server_token,
                api_key=self.api_key,
                authuser=self.authuser,
                timezone=self.timezone,
                obfuscated_gaia_id=self.obfuscated_gaia_id,
                process_session_base_url=self.process_session_base_url,
                verbose=self.verbose,
                personal_context_disabled=self._personal_context_disabled,
                memory_options_enabled=self._memory_options_enabled,
                auto_model_selection_enabled=self._auto_model_selection_enabled,
            )
        else:
            self._process_session.personal_context_disabled = self._personal_context_disabled
            self._process_session.memory_options_enabled = self._memory_options_enabled
            self._process_session.auto_model_selection_enabled = self._auto_model_selection_enabled
        return self._process_session

    _BOTGUARD_IDENTITY_COOKIES = (
        "__Secure-1PSID",
        "__Secure-3PSID",
        "SAPISID",
        "__Secure-1PAPISID",
        "__Secure-3PAPISID",
        "SID",
        "HSID",
        "SSID",
        "APISID",
        "OSID",
        "__Secure-OSID",
        "COMPASS",
    )

    def _google_cookie_values(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for cookie in self.cookies.jar:
            if not cookie.name or cookie.name in values:
                continue
            domain = (cookie.domain or "").lstrip(".").lower()
            if domain != "google.com" and not domain.endswith(".google.com"):
                continue
            if cookie.is_expired() or cookie.value is None:
                continue
            values[cookie.name] = str(cookie.value)
        return values

    def _cookie_header(self) -> str:
        """Serialize Google cookies from the jar as a Cookie request header."""
        values = self._google_cookie_values()
        return "; ".join(f"{name}={value}" for name, value in values.items())

    def _botguard_identity(self) -> tuple[tuple[str, str], ...]:
        values = self._google_cookie_values()
        return tuple((name, values.get(name, "")) for name in self._BOTGUARD_IDENTITY_COOKIES)

    def _ensure_botguard(self) -> BotGuardProvider:
        """Return the BotGuard sidecar provider, creating it lazily."""
        if self._botguard is None:
            self._botguard = BotGuardProvider(
                self._cookie_header(),
                node_path=os.getenv("GEMINI_BOTGUARD_NODE_PATH"),
                chrome_path=os.getenv("GEMINI_BOTGUARD_CHROME"),
                proxy=self.proxy,
                locale=self.language,
                timezone=self.timezone,
                user_agent=impersonated_user_agent(self.impersonate),
                identity=self._botguard_identity(),
                verbose=self.verbose,
            )
        return self._botguard

    async def _warm_botguard(self, botguard: BotGuardProvider) -> None:
        try:
            await botguard.start()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.verbose:
                logger.debug(f"BotGuard prewarm failed: {exc}")

    def _start_botguard_warmup(self) -> Task | None:
        """Start the sidecar during init, like the web page loading its BotGuard VM."""
        botguard = self._ensure_botguard()
        if not botguard.available:
            return None
        self._botguard_warmup_task = asyncio.create_task(self._warm_botguard(botguard))
        return self._botguard_warmup_task

    async def _close_botguard(self) -> None:
        warmup_task = self._botguard_warmup_task
        self._botguard_warmup_task = None
        if warmup_task:
            if not warmup_task.done():
                warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await warmup_task
        if self._botguard:
            try:
                await self._botguard.close()
            finally:
                self._botguard = None

    async def _generate_process_session(
        self,
        prompt: str,
        model: AvailableModel | None,
        chat: Optional["ChatSession"],
        temporary: bool,
        thinking_level: ThinkingLevel | str | None,
        session_state: dict[str, Any],
        req_file_data: list[Any] | None = None,
        skill_ids: list[str] | None = None,
        media_selection: ResolvedMediaSelection | None = None,
        edit_prompt: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
    ) -> AsyncGenerator[ModelOutput, None]:
        """Generate one turn through the WebChannel ``processSession`` transport."""
        selected = model or self._default_model()
        if selected is None:
            raise APIError("No model is available for processSession. Call client.init() first.")

        last_texts: dict[str, str] = session_state["last_texts"]
        last_thoughts: dict[str, str] = session_state["last_thoughts"]
        if isinstance(chat, ChatSession) and (
            (chat._temporary is not None and chat._temporary != temporary)
            or (temporary and chat._temporary is None and chat.cid)
        ):
            chat._reset_context()
        cid = chat.cid if chat else ""
        rid = chat.rid if chat else ""
        rcid = ""
        starting_rcid = chat.rcid if isinstance(chat, ChatSession) else ""
        produced = False
        saw_done = False
        turn_index = chat._turn_index if isinstance(chat, ChatSession) else 0
        conversation_token = chat._process_token if isinstance(chat, ChatSession) else ""
        attachments = self._process_attachments(req_file_data)
        prompt_in_meta = bool((media_selection and media_selection.prompt_in_meta) or edit_prompt)
        if edit_prompt and not cid:
            raise ValueError("edit_prompt requires a ChatSession with an existing chat id.")

        process_session = self._ensure_process_session()
        async with self._ps_lock:
            await process_session.connect(
                selected,
                thinking_level=thinking_level,
                temporary=temporary,
            )
            try:
                cookie_header = self._cookie_header()
                identity = self._botguard_identity()
                if self._botguard is not None and self._botguard.identity != identity:
                    # Only a change of the signed-in identity requires a fresh
                    # browser context. Volatile cookies (for example
                    # __Secure-1PSIDTS) are refreshed in place inside the
                    # sidecar so it does not restart on every query.
                    await self._close_botguard()
                botguard = self._ensure_botguard()
                bg_response, bg_salt = await botguard.snapshot(
                    query_text=prompt,
                    conversation_id=chat.cid if chat else "",
                    parent_request_id=chat.rid if chat else "",
                    parent_response_id=chat.rcid if chat else "",
                    cookie_header=cookie_header,
                )
                prompt_payload = process_session.prompt_payload(prompt, attachments, skill_ids)
                await process_session.send_context(
                    selected,
                    chat.metadata if chat else None,
                    temporary=temporary,
                    thinking_level=thinking_level,
                    turn_index=turn_index,
                    conversation_token=conversation_token,
                    attachments=attachments,
                    prompt=prompt,
                    media_selection=media_selection,
                    botguard_response=bg_response,
                    botguard_salt=bg_salt,
                    edit=edit_prompt,
                    task_mode=task_mode,
                    edit_parent_rid=edit_parent_rid,
                    edit_parent_rcid=edit_parent_rcid,
                    prompt_payload=prompt_payload if prompt_in_meta else None,
                )
                stream_task_events: list[dict[str, Any]] = []
                stream_progress: TaskProgress | None = None
                stream_progress_count = 0
                async for event in process_session.stream(
                    idle_timeout=min(self.timeout, self.watchdog_timeout),
                    first_frame_timeout=min(self.timeout, self.watchdog_timeout),
                    prompt_payload=None if prompt_in_meta else prompt_payload,
                ):
                    if event.task_progress:
                        stream_task_events.extend(event.task_progress)
                    if event.done:
                        saw_done = True
                    if event.cid:
                        cid = event.cid
                    if event.rid:
                        rid = event.rid
                    if event.rcid:
                        rcid = event.rcid
                    if isinstance(chat, ChatSession):
                        chat.metadata = [cid, rid, rcid]
                        if event.conversation_token:
                            chat._process_token = event.conversation_token

                    if event.model_id and selected.model_id and event.model_id != selected.model_id:
                        logger.debug(
                            f"processSession returned model {event.model_id!r} "
                            f"for requested {selected.model_id!r}."
                        )

                    candidate_data = event.candidate
                    deep_research_plan = None
                    deep_research_document = None
                    if candidate_data:
                        candidate_rcid = get_nested_value(candidate_data, [0], "")
                        if isinstance(candidate_rcid, str) and candidate_rcid:
                            rcid = candidate_rcid
                        (
                            text,
                            thoughts,
                            web_images,
                            generated_images,
                            generated_videos,
                            generated_media,
                            citations,
                            canvas_artifacts,
                            task_progress,
                        ) = self._parse_candidate(candidate_data, cid, rid, rcid)
                        if not text:
                            text = event.text
                        if plan_data := extract_deep_research_plan(
                            candidate_data, fallback_text=text
                        ):
                            deep_research_plan = DeepResearchPlan(
                                **plan_data, cid=chat.cid if isinstance(chat, ChatSession) else None
                            )
                        if doc_data := extract_deep_research_document(candidate_data):
                            deep_research_document = DeepResearchDocument(**doc_data)
                    else:
                        text = event.text
                        thoughts = ""
                        web_images = []
                        generated_images = []
                        generated_videos = []
                        generated_media = []
                        citations = []
                        canvas_artifacts = []
                        task_progress = None

                    if task_progress is None or not task_progress.events:
                        if stream_task_events and len(stream_task_events) != stream_progress_count:
                            stream_progress = TaskProgress.from_stream_events(stream_task_events)
                            stream_progress_count = len(stream_task_events)
                        if task_progress is None:
                            task_progress = stream_progress
                        elif (
                            stream_progress is not None
                            and stream_progress.events
                            and not task_progress.events
                        ):
                            # Keep the richer candidate payload when present, but
                            # fill missing streaming events for intermediate deltas.
                            task_progress = stream_progress

                    if isinstance(chat, ChatSession) and rcid:
                        chat.metadata = [cid, rid, rcid]
                        chat.rcid = rcid

                    has_content = bool(
                        text
                        or web_images
                        or generated_images
                        or generated_videos
                        or generated_media
                        or canvas_artifacts
                        or deep_research_plan
                        or deep_research_document
                        or task_progress
                    )
                    if not has_content:
                        continue

                    text_delta = ""
                    if text:
                        last_sent_text = last_texts.get(rcid) or last_texts.get("idx_0", "")
                        text_delta, new_full_text = get_delta_by_fp_len(
                            text,
                            last_sent_text,
                            is_final=event.done,
                        )
                        last_texts[rcid] = last_texts["idx_0"] = new_full_text
                    thoughts_delta = ""
                    if thoughts:
                        last_sent_thought = last_thoughts.get(rcid) or last_thoughts.get(
                            "idx_0", ""
                        )
                        thoughts_delta, new_full_thought = get_delta_by_fp_len(
                            thoughts,
                            last_sent_thought,
                            is_final=event.done,
                        )
                        last_thoughts[rcid] = last_thoughts["idx_0"] = new_full_thought
                    produced = True
                    yield ModelOutput(
                        metadata=[cid, rid],
                        candidates=[
                            Candidate(
                                rcid=rcid or event.rcid,
                                text=text,
                                text_delta=text_delta,
                                thoughts=thoughts or None,
                                thoughts_delta=thoughts_delta or None,
                                web_images=web_images,
                                generated_images=generated_images,
                                generated_videos=generated_videos,
                                generated_media=generated_media,
                                canvas_artifacts=canvas_artifacts,
                                citations=citations,
                                deep_research_plan=deep_research_plan,
                                deep_research_document=deep_research_document,
                                task_progress=task_progress,
                            )
                        ],
                    )

                if not saw_done and produced:
                    raise APIError(
                        "processSession stream ended before the turn completed.",
                        retryable=False,
                    )

                if not produced and cid and self._check_account_status():
                    # The protobuf state can omit text for some turns (for
                    # example when a tool produced the answer). `read_chat`
                    # still returns the final turn in the existing JSON shape.
                    # Only accept a genuinely new model turn; otherwise this
                    # would replay the previous assistant reply.
                    history = await self.read_chat(cid)
                    if history and history.turns:
                        for turn in history.turns:
                            if turn.role != "model" or not turn.model_output:
                                continue
                            recovered = turn.model_output
                            recovered_rcid = recovered.rcid
                            if (
                                recovered.candidates
                                and recovered_rcid
                                and recovered_rcid != starting_rcid
                            ):
                                rcid = recovered_rcid
                                rid = (
                                    recovered.metadata[1]
                                    if len(recovered.metadata) > 1 and recovered.metadata[1]
                                    else rid
                                )
                                if isinstance(chat, ChatSession):
                                    chat.metadata = [cid, rid, rcid]
                                    chat.rcid = rcid
                                produced = True
                                yield recovered
                                break
                            break

                if not produced:
                    raise APIError(
                        "processSession completed without producing any output. "
                        "The web protocol may have changed again.",
                        retryable=False,
                    )
                if isinstance(chat, ChatSession):
                    if not edit_prompt:
                        chat._turn_index = turn_index + 1
                    chat._temporary = temporary
            finally:
                await process_session.close()

    @staticmethod
    def _skill_ids(
        skills: Skill | str | Sequence[Skill | str] | None,
    ) -> list[str] | None:
        """Normalize skill objects, ids or sequences into a list of skill ids."""
        if skills is None:
            return None
        items: Sequence[Skill | str] = [skills] if isinstance(skills, (Skill, str)) else skills
        ids: list[str] = []
        for item in items:
            skill_id = item.id if isinstance(item, Skill) else str(item)
            if skill_id and skill_id not in ids:
                ids.append(skill_id)
        return ids or None

    def _combined_skill_ids(self, *values: Any) -> list[str] | None:
        ids: list[str] = []
        for value in values:
            for skill_id in self._skill_ids(value) or []:
                if skill_id not in ids:
                    ids.append(skill_id)
        return ids or None

    def _process_attachments(self, req_file_data: list[Any] | None) -> list[dict[str, str]] | None:
        """Convert uploaded-file data into WebChannel attachment descriptors."""
        if not req_file_data:
            return None
        attachments: list[dict[str, str]] = []
        for item in req_file_data:
            try:
                raw_url = item[0][0] if isinstance(item[0], list) else item[0]
                url = str(raw_url).strip()
                filename = str(item[1])
            except (TypeError, IndexError):
                continue
            if not url:
                continue
            mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            attachments.append(
                {
                    "url": url,
                    "filename": filename,
                    "mime_type": mime_type,
                    "uuid": str(uuid.uuid4()),
                }
            )
        return attachments or None

    def _mark_unauthenticated(self) -> None:
        """Record that Google rejected this client's credentials."""
        if self.account_status == AccountStatus.UNAUTHENTICATED:
            return
        self.account_status = AccountStatus.UNAUTHENTICATED
        logger.warning(
            f"Account status: {self.account_status.name} - {self.account_status.description}"
        )

    def _check_account_status(self, raise_error: bool = False) -> bool:
        """Check if the account is available for higher-level operations.

        Parameters
        ----------
        raise_error: `bool`, optional
            If `True`, raises `GeminiError` if the account is not available (defaults to `False`).
            If `False`, returns a boolean indicating availability.

        Returns
        -------
        `bool`
            `True` if account is AVAILABLE, `False` otherwise.

        Raises
        ------
        GeminiError
            If `raise_error` is `True` and account status is not AccountStatus.AVAILABLE.

        """
        is_available = self.account_status == AccountStatus.AVAILABLE
        if not is_available and raise_error:
            raise GeminiError(
                f"Permission denied. Account status: {self.account_status.name} - {self.account_status.description}"
            )
        return is_available

    async def generate_content(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        model: AvailableModel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        chat: Optional["ChatSession"] = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        edit_prompt: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
        **kwargs,
    ) -> ModelOutput:
        """Generates contents with prompt.

        Parameters
        ----------
        prompt: `str`
            Text prompt provided by user.
        files: `list[str | Path | bytes | io.BytesIO]`, optional
            List of file paths or byte streams to be attached.
        model: `AvailableModel | str`, optional
            Specify the model to use for generation. Pass a model name, alias or id string, or an
            `gemini_webapi.types.AvailableModel` from `list_models()`. Omit it to let Google use
            the account's default model.
        skills: `Skill | str | Sequence[Skill | str]`, optional
            Managed skill(s) to mention in the turn, matching the web UI's ``@skill`` chip.
        chat: `ChatSession`, optional
            Chat data to retrieve conversation history.
            If None, will automatically generate a new chat id when sending post request.
        temporary: `bool`, optional
            If set to `True`, the ongoing conversation will not show up in Gemini history.
        thinking_level: `ThinkingLevel | str`, optional
            Reasoning depth: `"low"`, `"medium"` or `"high"`. Defaults to
            `"low"`, the web UI's standard level.
        tool: `MediaTool | str`, optional
            One live tool to enable: `"image"`, `"video"`, `"music"`, `"canvas"`,
            `"search"`, or `"deep_research"`. Selecting multiple tools raises an error.
        image_options: `ImageOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="image"`.
        video_options: `VideoOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="video"`.
        music_options: `MusicOptions | dict`, optional
            Single-select duration/vocals/genre options for `tool="music"`.
        edit_prompt: `bool`, optional
            Send the live edit-prompt request shape instead of a normal turn.
        task_mode: `bool`, optional
            Run in Tasks mode and attach live progress to the output.
        edit_parent_rid: `str`, optional
            Parent model turn reply id for edit-prompt requests.
        edit_parent_rcid: `str`, optional
            Parent model turn reply candidate id for edit-prompt requests.
        kwargs: `dict`, optional
            Additional arguments which will be passed to the post request.
            Refer to `curl_cffi.requests.AsyncSession.request` for more information.

        Returns
        -------
        :class:`ModelOutput`
            Output data from gemini.google.com.

        Raises
        ------
        `AssertionError`
            If prompt is empty.
        `gemini_webapi.TimeoutError`
            If request timed out.
        `gemini_webapi.GeminiError`
            If no reply candidate found in response.
        `gemini_webapi.APIError`
            - If request failed with status code other than 200.
            - If response structure is invalid and failed to parse.

        """
        if self.auto_close:
            await self.reset_close_task()

        skill_ids = self._skill_ids(skills)
        media_selection = resolve_media_selection(
            tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
        )
        if any([files, media_selection, skill_ids]):
            self._check_account_status(raise_error=True)

        file_data = None
        if files:
            try:
                uploaded_urls = await asyncio.gather(
                    *(
                        upload_file(
                            file,
                            client=self._live_client,
                            push_id=self.push_id,
                            verbose=self.verbose,
                            client_pctx=self.client_pctx,
                            upload_base_url=self.upload_base_url,
                        )
                        for file in files
                    )
                )
            except AuthError:
                self._mark_unauthenticated()
                raise
            file_data = [
                [[url], parse_file_name(file)]
                for url, file in zip(uploaded_urls, files, strict=True)
            ]

        try:
            session_state = {
                "last_texts": {},
                "last_thoughts": {},
            }
            output = None
            async for chunk in self._generate(
                prompt=prompt,
                req_file_data=file_data,
                model=model,
                chat=chat,
                temporary=temporary,
                session_state=session_state,
                thinking_level=thinking_level,
                skill_ids=skill_ids,
                media_selection=media_selection,
                edit_prompt=edit_prompt,
                task_mode=task_mode,
                edit_parent_rid=edit_parent_rid,
                edit_parent_rcid=edit_parent_rcid,
                **kwargs,
            ):
                has_payload = bool(
                    chunk.text
                    or chunk.images
                    or chunk.videos
                    or chunk.media
                    or chunk.canvas_artifacts
                    or chunk.deep_research_plan
                    or chunk.deep_research_document
                    or chunk.citations
                )
                if output is None or has_payload:
                    output = chunk
                elif chunk.task_progress:
                    # Trailing progress-only frame: keep the answer text but
                    # attach the latest task progress.
                    for candidate in output.candidates:
                        candidate.task_progress = chunk.task_progress
                    output.metadata = chunk.metadata or output.metadata

            if output is None:
                raise GeminiError("Failed to generate contents. No output data found in response.")

            if isinstance(chat, ChatSession):
                output.metadata = chat.metadata
                chat.last_output = output
                if task_mode:
                    chat._task_mode = True
                    if chat.cid and output.task_progress is None:
                        try:
                            history = await self.read_chat(chat.cid, limit=5)
                            if history:
                                for turn in history.turns:
                                    if (
                                        turn.role == "model"
                                        and turn.model_output
                                        and turn.model_output.task_progress
                                    ):
                                        for candidate in output.candidates:
                                            candidate.task_progress = (
                                                turn.model_output.task_progress
                                            )
                                        chat.last_output = output
                                        break
                        except Exception as exc:
                            logger.debug(f"Task progress refresh failed for {chat.cid!r}: {exc}")

            return output

        finally:
            if files:
                for file in files:
                    if isinstance(file, io.BytesIO):
                        file.close()

    async def generate_content_stream(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        model: AvailableModel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        chat: Optional["ChatSession"] = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        edit_prompt: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
        **kwargs,
    ) -> AsyncGenerator[ModelOutput, None]:
        """Generates contents with prompt in streaming mode.

        This method sends a request to Gemini and yields partial responses as they arrive.
        It automatically calculates the text delta (new characters) to provide a smooth
        streaming experience. It parses length-prefixed response frames incrementally
        so large unfinished frames are not rescanned after every network chunk. It also
        continuously updates chat metadata and candidate IDs.

        Parameters
        ----------
        prompt: `str`
            Text prompt provided by user.
        files: `list[str | Path | bytes | io.BytesIO]`, optional
            List of file paths or byte streams to be attached.
        model: `AvailableModel | str`, optional
            Specify the model to use for generation, by name or as a model from `list_models()`.
            Omit it to let Google use the account's default model.
        skills: `Skill | str | Sequence[Skill | str]`, optional
            Managed skill(s) to mention in the turn.
        chat: `ChatSession`, optional
            Chat data to retrieve conversation history.
        temporary: `bool`, optional
            If set to `True`, the ongoing conversation will not show up in Gemini history.
        thinking_level: `ThinkingLevel | str`, optional
            Reasoning depth: `"low"`, `"medium"` or `"high"`. Defaults to
            `"low"`, the web UI's standard level.
        tool: `MediaTool | str`, optional
            One live tool to enable: `"image"`, `"video"`, `"music"`, `"canvas"`,
            `"search"`, or `"deep_research"`. Selecting multiple tools raises an error.
        image_options: `ImageOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="image"`.
        video_options: `VideoOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="video"`.
        music_options: `MusicOptions | dict`, optional
            Single-select duration/vocals/genre options for `tool="music"`.
        edit_prompt: `bool`, optional
            Send the live edit-prompt request shape instead of a normal turn.
        task_mode: `bool`, optional
            Run in Tasks mode and attach live progress to each chunk.
        edit_parent_rid: `str`, optional
            Parent model turn reply id for edit-prompt requests.
        edit_parent_rcid: `str`, optional
            Parent model turn reply candidate id for edit-prompt requests.
        kwargs: `dict`, optional
            Additional arguments passed to `curl_cffi.requests.AsyncSession.stream`.

        Yields
        ------
        :class:`ModelOutput`
            Partial output data. The `text_delta` attribute contains only the NEW characters
            received since the last yield.

        Raises
        ------
        `gemini_webapi.APIError`
            If the request fails or response structure is invalid.
        `gemini_webapi.TimeoutError`
            If the stream request times out.

        """
        if self.auto_close:
            await self.reset_close_task()

        skill_ids = self._skill_ids(skills)
        media_selection = resolve_media_selection(
            tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
        )
        if any([files, media_selection, skill_ids]):
            self._check_account_status(raise_error=True)

        file_data = None
        if files:
            try:
                uploaded_urls = await asyncio.gather(
                    *(
                        upload_file(
                            file,
                            client=self._live_client,
                            push_id=self.push_id,
                            verbose=self.verbose,
                            client_pctx=self.client_pctx,
                            upload_base_url=self.upload_base_url,
                        )
                        for file in files
                    )
                )
            except AuthError:
                self._mark_unauthenticated()
                raise
            file_data = [
                [[url], parse_file_name(file)]
                for url, file in zip(uploaded_urls, files, strict=True)
            ]

        try:
            session_state = {
                "last_texts": {},
                "last_thoughts": {},
            }
            output = None
            async for output in self._generate(
                prompt=prompt,
                req_file_data=file_data,
                model=model,
                chat=chat,
                temporary=temporary,
                session_state=session_state,
                thinking_level=thinking_level,
                skill_ids=skill_ids,
                media_selection=media_selection,
                edit_prompt=edit_prompt,
                task_mode=task_mode,
                edit_parent_rid=edit_parent_rid,
                edit_parent_rcid=edit_parent_rcid,
                **kwargs,
            ):
                yield output

            if output and isinstance(chat, ChatSession):
                output.metadata = chat.metadata
                chat.last_output = output
                if task_mode:
                    chat._task_mode = True

        finally:
            if files:
                for file in files:
                    if isinstance(file, io.BytesIO):
                        file.close()

    @running(retry=5)
    async def _generate(
        self,
        prompt: str,
        req_file_data: list[Any] | None = None,
        model: AvailableModel | str | None = None,
        chat: Optional["ChatSession"] = None,
        temporary: bool = False,
        session_state: dict[str, Any] | None = None,
        thinking_level: ThinkingLevel | str | None = None,
        skill_ids: list[str] | None = None,
        media_selection: ResolvedMediaSelection | None = None,
        edit_prompt: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
        **kwargs,
    ) -> AsyncGenerator[ModelOutput, None]:
        """Send one content-generation turn over the processSession transport."""
        assert prompt, "Prompt cannot be empty."

        selected: AvailableModel | None
        if model is None or isinstance(model, AvailableModel):
            selected = model
        elif isinstance(model, str):
            selected = self._resolve_model_by_name(model)
        else:
            raise TypeError(
                f"'model' must be an `AvailableModel`, string or None; got `{type(model).__name__}`"
            )

        model_label = selected.model_name if selected else "the default model"
        if selected is not None and not selected.is_available:
            raise GeminiError(
                f"{model_label} is not available for use. Account status: {self.account_status.name} - {self.account_status.description}"
            )

        chat_backup: dict[str, Any] | None = None
        if chat:
            chat_backup = {
                "metadata": (
                    chat.metadata if getattr(chat, "metadata", None) else DEFAULT_METADATA
                ),
                "cid": getattr(chat, "cid", ""),
                "rid": getattr(chat, "rid", ""),
                "rcid": getattr(chat, "rcid", ""),
                "_turn_index": getattr(chat, "_turn_index", 0),
                "_process_token": getattr(chat, "_process_token", ""),
            }

        if session_state is None:
            session_state = {
                "last_texts": {},
                "last_thoughts": {},
            }

        target_model = (
            selected or (self._task_model() if task_mode else None) or self._default_model()
        )
        if target_model is None:
            raise APIError("No model is available for processSession. Call client.init() first.")

        yielded = False
        try:
            async for process_output in self._generate_process_session(
                prompt=prompt,
                model=target_model,
                chat=chat,
                temporary=temporary,
                thinking_level=thinking_level,
                session_state=session_state,
                req_file_data=req_file_data,
                skill_ids=skill_ids,
                media_selection=media_selection,
                edit_prompt=edit_prompt,
                task_mode=task_mode,
                edit_parent_rid=edit_parent_rid,
                edit_parent_rcid=edit_parent_rcid,
            ):
                yielded = True
                yield process_output
        except UsageLimitExceededError as exc:
            if not yielded and chat and chat_backup:
                chat.metadata = chat_backup["metadata"]
                chat.cid = chat_backup["cid"]
                chat.rid = chat_backup["rid"]
                chat.rcid = chat_backup["rcid"]
                chat._turn_index = chat_backup["_turn_index"]
                chat._process_token = chat_backup["_process_token"]
            enriched = await self._enrich_usage_limit_error(exc)
            if enriched is not exc:
                raise enriched from exc
            raise
        except (APIError, AuthError, GeminiError) as exc:
            if isinstance(exc, AuthError):
                self._mark_unauthenticated()
            if not yielded and chat and chat_backup:
                chat.metadata = chat_backup["metadata"]
                chat.cid = chat_backup["cid"]
                chat.rid = chat_backup["rid"]
                chat.rcid = chat_backup["rcid"]
                chat._turn_index = chat_backup["_turn_index"]
                chat._process_token = chat_backup["_process_token"]
            raise

    async def _enrich_usage_limit_error(
        self, exc: UsageLimitExceededError
    ) -> UsageLimitExceededError:
        """Fill missing recovery time from the usage pools when possible."""
        try:
            usage = self._usage_info or await self.fetch_usage_info()
        except Exception:
            return exc
        pools = usage.get("pools") or []
        resets: list[tuple[datetime, str]] = []
        details: list[str] = []
        for pool in pools:
            raw = pool.get("window_refreshes_at")
            label = str(pool.get("window") or pool.get("pool_type") or "unknown")
            if raw:
                try:
                    parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                except ValueError:
                    parsed = None
                if parsed is not None:
                    resets.append((parsed, label))
            details.append(f"{label}={raw or 'unknown'}")
        if details:
            logger.error(
                "Usage limit exceeded recovery windows: "
                + ", ".join(details)
                + (f" | code={exc.code}" if exc.code is not None else "")
            )
        if exc.reset_time is None and resets:
            resets.sort(key=lambda item: item[0])
            nearest = resets[0][0]
            return UsageLimitExceededError(
                exc.message,
                code=exc.code,
                reset_time=nearest,
            )
        return exc

    def _parse_candidate(
        self, candidate_data: list[Any], cid: str, rid: str, rcid: str
    ) -> tuple[
        str,
        str,
        list[WebImage],
        list[GeneratedImage],
        list[GeneratedVideo],
        list[GeneratedMedia],
        list[Citation],
        list[Any],
        Any,
    ]:
        """Parses individual candidate data from the Gemini response.

        Parameters
        ----------
        candidate_data: `list[Any]`
            The raw candidate list from the API response.
        cid: `str`
            Chat ID.
        rid: `str`
            Reply ID.
        rcid: `str`
            Reply candidate ID.

        Returns
        -------
        `tuple[str, str, list[WebImage], list[GeneratedImage], list[GeneratedVideo], list[GeneratedMedia], list[Citation]]`
            By order, the returned tuple contains:
                - text: The main response text.
                - thoughts: The model's reasoning or internal thoughts.
                - web_images: List of images found on the web.
                - generated_images: List of images generated by the model.
                - generated_videos: List of videos generated by the model.
                - generated_media: List of media (music/audio) generated by the model.
                - citations: Web sources resolving the `[cite: N]` markers in the text.

        """
        text = get_nested_value(candidate_data, [1, 0], "")
        if CARD_CONTENT_RE.match(text):
            text = get_nested_value(candidate_data, [22, 0]) or text
        gif_urls = list(dict.fromkeys(GENERATED_GIF_RE.findall(text)))

        # Cleanup googleusercontent artifacts
        text = ARTIFACTS_RE.sub("", text)

        thoughts = get_nested_value(candidate_data, [37, 0, 0]) or ""

        # Image handling
        web_images = []
        for img_idx, web_img_data in enumerate(
            get_rich_content_field(candidate_data, Field.WEB_IMAGES, [])
        ):
            url = get_nested_value(web_img_data, [0, 0, 0])
            if url:
                web_images.append(
                    WebImage(
                        url=url,
                        title=f"[Image {img_idx + 1}]",
                        alt=get_nested_value(web_img_data, [0, 4], ""),
                        proxy=self.proxy,
                        client=self.client,
                    )
                )

        # The positional slot and the sparse key "8" are the same field 7, not the separate
        # "plain" and "image to image" sources a previous concatenation implied, so only one
        # of the two is ever populated.
        generated_images = []
        for img_idx, gen_img_data in enumerate(
            get_nested_value(
                get_rich_content_field(candidate_data, Field.GENERATED_IMAGES), [0], []
            )
        ):
            url = get_nested_value(gen_img_data, [0, 3, 3])
            if url:
                image_id = (
                    get_nested_value(gen_img_data, [1, 0])
                    or f"http://googleusercontent.com/image_generation_content/{img_idx}"
                )

                generated_images.append(
                    GeneratedImage(
                        url=url,
                        title=f"[Generated Image {img_idx}]",
                        alt=get_nested_value(gen_img_data, [0, 3, 2], ""),
                        proxy=self.proxy,
                        client=self.client,
                        client_ref=self,
                        cid=cid,
                        rid=rid,
                        rcid=rcid,
                        image_id=image_id,
                        raw_generation_data=gen_img_data,
                        raw_generation_index=img_idx,
                    )
                )
        for gif_idx, url in enumerate(gif_urls):
            if any(image.url == url for image in generated_images):
                continue
            generated_images.append(
                GeneratedGif(
                    url=url,
                    title=f"[Generated GIF {gif_idx}]",
                    proxy=self.proxy,
                    client=self.client,
                    client_ref=self,
                    cid=cid,
                    rid=rid,
                    rcid=rcid,
                    image_id=url,
                )
            )

        # Video handling
        generated_videos = []
        video_info = get_nested_value(
            get_rich_content_field(candidate_data, Field.VIDEO), [0, 0, 0], []
        )
        if video_info:
            urls = get_nested_value(video_info, [0, 7], [])
            if len(urls) >= 2:
                generated_videos.append(
                    GeneratedVideo(
                        url=urls[1],
                        thumbnail=urls[0],
                        cid=cid,
                        rid=rid,
                        rcid=rcid,
                        client_ref=self,
                        proxy=self.proxy,
                    )
                )

        # Media (Music) handling
        generated_media = []
        media_data = get_rich_content_field(candidate_data, Field.MEDIA, [])
        if media_data:
            mp3_url = ""
            mp3_thumb = ""
            mp3_list = get_nested_value(media_data, [0, 1, 7], [])
            if len(mp3_list) >= 2:
                mp3_thumb = mp3_list[0]
                mp3_url = mp3_list[1]

            mp4_url = ""
            mp4_thumb = ""
            mp4_list = get_nested_value(media_data, [1, 1, 7], [])
            if len(mp4_list) >= 2:
                mp4_thumb = mp4_list[0]
                mp4_url = mp4_list[1]

            if mp3_url or mp4_url:
                generated_media.append(
                    GeneratedMedia(
                        url=mp4_url,
                        thumbnail=mp4_thumb,
                        mp3_url=mp3_url,
                        mp3_thumbnail=mp3_thumb,
                        cid=cid,
                        rid=rid,
                        rcid=rcid,
                        client_ref=self,
                        proxy=self.proxy,
                    )
                )

        # An ordinary turn can carry `[cite: N]` markers too, not just a research report,
        # with the sources published separately as field 43. It happens irregularly - most
        # turns publish no field 43 at all - so an empty list here is the normal case.
        citations = [
            Citation(**source)
            for source in extract_citations(get_rich_content_field(candidate_data, Field.CITATIONS))
        ]
        canvas_artifacts = extract_canvas_artifacts(candidate_data)
        task_progress = None
        try:
            task_progress = TaskProgress.from_candidate(candidate_data)
        except Exception:
            task_progress = None

        return (
            text,
            thoughts,
            web_images,
            generated_images,
            generated_videos,
            generated_media,
            citations,
            canvas_artifacts,
            task_progress,
        )

    @staticmethod
    def _image_gq_hash(response_id: str, ch: int, index: int) -> str:
        """Reproduce the web frontend's fallback image suffix hash (16 hex chars)."""
        text = f"{response_id}_{ch}_{index}"
        h1 = 3735928559
        h2 = 1103547991

        def imul(a: int, b: int) -> int:
            return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF

        for char in text:
            value = ord(char)
            h1 = imul(h1 ^ value, 2654435761)
            h2 = imul(h2 ^ value, 1597334677)
        h1 = (imul(h1 ^ (h1 >> 16), 2246822507) ^ imul(h2 ^ (h2 >> 13), 3266489909)) & 0xFFFFFFFF
        h2 = (imul(h2 ^ (h2 >> 16), 2246822507) ^ imul(h1 ^ (h1 >> 13), 3266489909)) & 0xFFFFFFFF
        return f"{h1:08x}{h2:08x}"

    def _image_action_block(
        self,
        image_data: Any,
        image_id: str,
        *,
        response_id: str = "",
        image_index: int = 0,
    ) -> list[Any]:
        """Build the per-image payload block shared by download and edit requests."""
        if not (isinstance(image_data, list) and image_data):
            return [
                [None, None, None, [None, None, None, None, None, ""]],
                [image_id, 0],
                None,
                [19, ""],
                None,
                None,
                None,
                None,
                None,
                "",
            ]
        token = (
            get_nested_value(image_data, [0, 0, 3, 5], "")
            or get_nested_value(image_data, [0, 3, 5], "")
            or ""
        )
        suffix = get_nested_value(image_data, [9], "") or ""
        if not isinstance(suffix, str):
            suffix = ""
        if not suffix and response_id:
            meta2 = get_nested_value(image_data, [2])
            w_ch = 0
            if isinstance(meta2, list) and len(meta2) > 1 and isinstance(meta2[1], int):
                w_ch = meta2[1]
            elif isinstance(meta2, dict) and isinstance(meta2.get(2), int):
                w_ch = meta2[2]
            suffix = self._image_gq_hash(response_id, w_ch, image_index)
        action = image_data[3] if isinstance(image_data[3], list) else []
        meta: list[Any] = list(action[:23])
        while len(meta) < 23:
            meta.append(None)
        if not (isinstance(meta[1], str) and meta[1]):
            meta[1] = get_nested_value(image_data, [3, 24, 2], "") or ""
        if meta[16] is False:
            meta[16] = 0
        meta[20] = None
        if meta[22] is None:
            meta[22] = get_nested_value(image_data, [3, 22])
        return [
            [None, None, None, [None, None, None, None, None, token]],
            [image_id, 0],
            None,
            meta,
            None,
            None,
            None,
            None,
            get_nested_value(image_data, [8], "") or "",
            suffix,
        ]

    async def _get_full_size_image(
        self,
        cid: str,
        rid: str,
        rcid: str,
        image_id: str,
        image_data: Any = None,
        image_index: int = 0,
    ) -> str | None:
        """Get the full-size URL of an image using the image-download payload."""
        try:
            block = self._image_action_block(
                image_data,
                image_id,
                response_id=rcid,
                image_index=image_index,
            )
            suffix = block[9] if isinstance(block[9], str) else ""
            payload = [
                block,
                [rid, rcid, cid, None, suffix],
                1,
                0,
                1,
            ]

            response = await self._batch_execute(
                [
                    RPCData(
                        rpcid=GRPC.DOWNLOAD_GENERATED_IMAGE,
                        payload=msgspec.json.encode(payload).decode("utf-8"),
                    ),
                ]
            )

            response_data = extract_json_from_response(response.text)
            return get_nested_value(
                msgspec.json.decode(get_nested_value(response_data, [0, 2], "[]")), [0]
            )
        except Exception:
            logger.debug("_get_full_size_image Could not retrieve full size URL via RPC.")
            return None

    async def edit_image(self, prompt: str, image: GeneratedImage, **kwargs) -> ModelOutput:
        """Edit a previously generated image in its conversation."""
        if not prompt:
            raise ValueError("Prompt cannot be empty.")
        if not image.cid or not image.rid:
            raise ValueError("edit_image requires a GeneratedImage with cid and rid.")
        block = self._image_action_block(
            image.raw_generation_data,
            image.image_id,
            response_id=image.rcid,
            image_index=image.raw_generation_index,
        )
        im_token = (
            get_nested_value(image.raw_generation_data, [8], "") or ""
            if isinstance(image.raw_generation_data, list) and image.raw_generation_data
            else ""
        )
        payload = [
            [None, None, None, None, None, 0, None, [prompt]],
            None,
            [image.cid, image.rid],
            block,
            None,
            im_token,
        ]
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.EDIT_GENERATED_IMAGE,
                    payload=msgspec.json.encode(payload).decode("utf-8"),
                )
            ],
            source_path=f"/app/{image.cid.removeprefix('c_')}",
            **kwargs,
        )
        data: Any = None
        try:
            data = next(self._parse_rpc_results(response.text, GRPC.EDIT_GENERATED_IMAGE))
        except Exception:
            data = None
        new_cid = get_nested_value(data, [8], image.cid) if data is not None else image.cid
        new_rid = get_nested_value(data, [3], image.rid) if data is not None else image.rid
        new_rcid = get_nested_value(data, [7], "") if data is not None else ""
        try:
            history = await self.read_chat(new_cid, limit=5)
            if history and history.turns:
                for turn in history.turns:
                    if turn.role == "model" and turn.model_output and turn.model_output.images:
                        return turn.model_output
        except Exception as exc:
            logger.debug(f"edit_image read_chat refresh failed: {exc}")
        url = None
        if data is not None:
            url = get_nested_value(data, [0, 0, 0, 3, 3]) or get_nested_value(
                data, [0, 0, 0, 0, 3, 3]
            )
        if not url:
            raise APIError("Image edit completed but no edited image was returned.")
        edited = GeneratedImage(
            url=url,
            title="[Generated Image]",
            alt="",
            proxy=self.proxy,
            client=self.client,
            client_ref=self,
            cid=new_cid,
            rid=new_rid,
            rcid=new_rcid,
            image_id=image.image_id,
        )
        return ModelOutput(
            metadata=[new_cid, new_rid],
            candidates=[
                Candidate(
                    rcid=new_rcid,
                    text="",
                    text_delta="",
                    generated_images=[edited],
                )
            ],
        )

    @running(retry=2)
    async def _batch_execute(
        self,
        payloads: list[RPCData],
        source_path: str = "/app",
        close_on_error: bool = True,
        **kwargs,
    ) -> Response:
        """Execute a batch of requests to Gemini API.

        The batch execution model header is parsed as JSPB data, extended with
        the current client session id as its trailing value, and serialized back
        into the header string before it is sent.

        Parameters
        ----------
        payloads: `list[RPCData]`
            List of `gemini_webapi.types.RPCData` objects to be executed.
        kwargs: `dict`, optional
            Additional arguments which will be passed to the post request.
            Refer to `curl_cffi.requests.AsyncSession.request` for more information.

        Returns
        -------
        :class:`curl_cffi.requests.Response`
            Response object containing the result of the batch execution.

        """
        _reqid = self._reqid
        self._reqid += 100000

        try:
            params: dict[str, Any] = {
                "rpcids": ",".join([p.rpcid for p in payloads]),
                "hl": self.language,
                "_reqid": _reqid,
                "rt": "c",
                "source-path": source_path,
            }
            if self.build_label:
                params["bl"] = self.build_label
            if self.session_id:
                params["f.sid"] = self.session_id

            selected_model = self._default_model()
            model_headers = build_model_headers(
                self._model_header_context(selected_model),
                session_uuid=self._sessionid,
                include_model=selected_model is not None,
            )
            # batchexecute uses the JSON/JSPB representation; the binary variants
            # belong to the processSession WebChannel.
            batch_exec_headers = {
                key: value
                for key, value in model_headers.items()
                if key in ("x-goog-ext-525001261-jspb", "x-goog-ext-73010989-jspb")
            }

            request_headers = {
                **Headers.GEMINI.value,
                **batch_exec_headers,
                **Headers.SAME_DOMAIN.value,
            }

            response = await self._live_client.post(
                Endpoint.BATCH_EXEC,
                params=params,
                headers=request_headers,
                data={
                    "at": self.access_token or "",  # Guest sessions have no SNlM0e token
                    "f.req": msgspec.json.encode(
                        [[payload.serialize() for payload in payloads]]
                    ).decode("utf-8"),
                },
                **kwargs,
            )

            if self.verbose:
                logger.debug(
                    f"HTTP Request: POST {Endpoint.BATCH_EXEC} [{response.status_code}] (HTTP/{format_http_version(response.http_version)})"
                )
        except ReadTimeout:
            raise TimeoutError(
                "The request timed out while waiting for Gemini to respond. This often happens with very long prompts "
                "or complex file analysis. Try increasing the 'timeout' value when initializing GeminiClient."
            ) from None

        # During init, fail instead of closing: the retry would re-enter init() and deadlock.
        if self._initializing:
            close_on_error = False

        if response.status_code != 200:
            if response.status_code == 401:
                self._mark_unauthenticated()
                if close_on_error:
                    await self.close()
                raise AuthError(
                    f"Batch execution authentication failed with status code {response.status_code}"
                )
            if close_on_error:
                await self.close()
            raise APIError(
                f"Batch execution failed with status code {response.status_code}",
                status_code=response.status_code,
                response=response,
            )

        return response

    def start_chat(self, **kwargs) -> "ChatSession":
        """Returns a `ChatSession` object attached to this client.

        Parameters
        ----------
        kwargs: `dict`, optional
            Additional arguments which will be passed to the chat session.
            Refer to `gemini_webapi.ChatSession` for more information.

        Returns
        -------
        :class:`ChatSession`
            Empty chat session object for retrieving conversation history.

        """
        return ChatSession(geminiclient=self, **kwargs)


class ChatSession:
    """Chat data to retrieve conversation history. Only if all 3 ids are provided will the conversation history be retrieved.

    Parameters
    ----------
    geminiclient: `GeminiClient`
        Async requests client interface for gemini.google.com.
    metadata: `list[str]`, optional
        List of chat metadata `[cid, rid, rcid]`, can be shorter than 3 elements, like `[cid, rid]` or `[cid]` only.
    cid: `str`, optional
        Chat ID, if provided together with metadata, will override the first value in it.
    rid: `str`, optional
        Reply ID, if provided together with metadata, will override the second value in it.
    rcid: `str`, optional
        Reply candidate ID, if provided together with metadata, will override the third value in it.
    model: `AvailableModel | str`, optional
        Specify the model to use for generation. Pass a model name, alias or id string, or an
        `gemini_webapi.types.AvailableModel` from `list_models()`. Omit it to let Google use the
        account's default model.
    skills: `Skill | str | Sequence[Skill | str]`, optional
        Managed skill(s) attached to turns in this session.

    """

    __slots__ = [
        "__metadata",
        "_process_token",
        "_task_mode",
        "_temporary",
        "_turn_index",
        "geminiclient",
        "last_output",
        "model",
        "skills",
    ]

    def __init__(
        self,
        geminiclient: GeminiClient,
        metadata: list[str | None] | None = None,
        cid: str = "",  # chat id
        rid: str = "",  # reply id
        rcid: str = "",  # reply candidate id
        model: AvailableModel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
    ):
        self.__metadata: list[Any] = DEFAULT_METADATA.copy()
        self.geminiclient: GeminiClient = geminiclient
        self.last_output: ModelOutput | None = None
        self.model: AvailableModel | str | None = model
        self.skills = skills
        self._turn_index: int = 0
        self._process_token: str = ""
        self._temporary: bool | None = None
        self._task_mode: bool = False

        if metadata:
            self.metadata = metadata
        if cid:
            self.cid = cid
        if rid:
            self.rid = rid
        if rcid:
            self.rcid = rcid

    def _reset_context(self) -> None:
        """Drop prior conversation state when switching temporary mode."""
        self.__metadata = DEFAULT_METADATA.copy()
        self.last_output = None
        self._turn_index = 0
        self._process_token = ""

    def __str__(self):
        return f"ChatSession(cid={self.cid!r}, rid={self.rid!r}, rcid={self.rcid!r})"

    __repr__ = __str__

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        # update conversation history when last output is updated
        if name == "last_output" and isinstance(value, ModelOutput):
            self.metadata = value.metadata
            self.rcid = value.rcid

    async def send_message(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        task_mode: bool | None = None,
        **kwargs,
    ) -> ModelOutput:
        """Generates contents with prompt.
        Use as a shortcut for `GeminiClient.generate_content(prompt, files, self)`.

        Parameters
        ----------
        prompt: `str`
            Text prompt provided by user.
        files: `list[str | Path | bytes | io.BytesIO]`, optional
            List of file paths or byte streams to be attached.
        temporary: `bool`, optional
            If set to `True`, the ongoing conversation will not show up in Gemini history.
            Switching temporary mode within a chat session will clear the previous context
            and create a new chat session under the hood.
        thinking_level: `ThinkingLevel | str`, optional
            Reasoning depth: `"low"`, `"medium"` or `"high"`. Defaults to
            `"low"`, the web UI's standard level.
        tool: `MediaTool | str`, optional
            One live tool to enable: `"image"`, `"video"`, `"music"`, `"canvas"`,
            `"search"`, or `"deep_research"`. Selecting multiple tools raises an error.
        image_options: `ImageOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="image"`.
        video_options: `VideoOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="video"`.
        music_options: `MusicOptions | dict`, optional
            Single-select duration/vocals/genre options for `tool="music"`.
        task_mode: `bool | None`, optional
            Run in Tasks mode; defaults to the session's current task
            mode after it has been enabled once.
        kwargs: `dict`, optional
            Additional arguments which will be passed to the post request.
            Refer to `curl_cffi.requests.AsyncSession.request` for more information.

        Returns
        -------
        :class:`ModelOutput`
            Output data from gemini.google.com.

        Raises
        ------
        `AssertionError`
            If prompt is empty.
        `gemini_webapi.TimeoutError`
            If request timed out.
        `gemini_webapi.GeminiError`
            If no reply candidate found in response.
        `gemini_webapi.APIError`
            - If request failed with status code other than 200.
            - If response structure is invalid and failed to parse.

        """
        return await self.geminiclient.generate_content(
            prompt=prompt,
            files=files,
            model=self.model,
            skills=self.geminiclient._combined_skill_ids(self.skills, skills),
            chat=self,
            temporary=temporary,
            thinking_level=thinking_level,
            tool=tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
            task_mode=self._task_mode if task_mode is None else task_mode,
            **kwargs,
        )

    async def edit_prompt(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        turn_index: int | None = None,
        rid: str | None = None,
        rcid: str | None = None,
        history_limit: int = 20,
        **kwargs,
    ) -> ModelOutput:
        """Edit a user prompt and regenerate from it.

        ``turn_index`` selects a user prompt in chronological order (0 = oldest
        fetched prompt) and resolves the preceding model turn's ``rid``/``rcid``
        that the edit context carries in ``conversation[3]``. Leave it
        ``None`` to send empty parent ids (the first-turn edit shape), or
        pass ``rid``/``rcid`` explicitly.
        """
        if not self.cid:
            raise ValueError("edit_prompt requires a chat with an existing chat id.")
        edit_parent_rid, edit_parent_rcid = await self._resolve_edit_parent(
            turn_index, rid, rcid, history_limit
        )
        return await self.geminiclient.generate_content(
            prompt=prompt,
            files=files,
            model=self.model,
            skills=self.geminiclient._combined_skill_ids(self.skills, skills),
            chat=self,
            temporary=temporary,
            thinking_level=thinking_level,
            tool=tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
            edit_prompt=True,
            task_mode=self._task_mode,
            edit_parent_rid=edit_parent_rid,
            edit_parent_rcid=edit_parent_rcid,
            **kwargs,
        )

    async def _resolve_edit_parent(
        self,
        turn_index: int | None,
        rid: str | None,
        rcid: str | None,
        history_limit: int = 20,
    ) -> tuple[str, str]:
        edit_parent_rid = rid or ""
        edit_parent_rcid = rcid or ""
        if turn_index is not None and not (rid or rcid):
            if turn_index < 0:
                raise ValueError("turn_index must be >= 0")
            history = await self.read_history(limit=max(history_limit, turn_index + 3))
            if not history or not history.turns:
                raise ValueError(f"No history found for chat {self.cid!r}.")
            chronological = list(reversed(history.turns))
            user_positions = [
                index for index, turn in enumerate(chronological) if turn.role == "user"
            ]
            if turn_index >= len(user_positions):
                raise IndexError(
                    f"turn_index {turn_index} is out of range; found "
                    f"{len(user_positions)} user prompt(s)."
                )
            position = user_positions[turn_index]
            for index in range(position - 1, -1, -1):
                turn = chronological[index]
                if turn.role == "model" and turn.model_output:
                    metadata = turn.model_output.metadata
                    edit_parent_rid = (
                        metadata[1] if len(metadata) > 1 and isinstance(metadata[1], str) else ""
                    )
                    edit_parent_rcid = turn.model_output.rcid or ""
                    break
        return edit_parent_rid, edit_parent_rcid

    async def edit_prompt_stream(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        turn_index: int | None = None,
        rid: str | None = None,
        rcid: str | None = None,
        history_limit: int = 20,
        **kwargs,
    ) -> AsyncGenerator[ModelOutput, None]:
        """Streaming version of :meth:`edit_prompt`."""
        if not self.cid:
            raise ValueError("edit_prompt requires a chat with an existing chat id.")
        edit_parent_rid, edit_parent_rcid = await self._resolve_edit_parent(
            turn_index, rid, rcid, history_limit
        )
        async for chunk in self.geminiclient.generate_content_stream(
            prompt=prompt,
            files=files,
            model=self.model,
            skills=self.geminiclient._combined_skill_ids(self.skills, skills),
            chat=self,
            temporary=temporary,
            thinking_level=thinking_level,
            tool=tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
            edit_prompt=True,
            task_mode=self._task_mode,
            edit_parent_rid=edit_parent_rid,
            edit_parent_rcid=edit_parent_rcid,
            **kwargs,
        ):
            yield chunk

    async def send_message_stream(
        self,
        prompt: str,
        files: list[str | Path | bytes | io.BytesIO] | None = None,
        temporary: bool = False,
        thinking_level: ThinkingLevel | str | None = None,
        skills: Skill | str | Sequence[Skill | str] | None = None,
        tool: MediaTool | str | Sequence[MediaTool | str] | None = None,
        image_options: ImageOptions | dict[str, Any] | None = None,
        video_options: VideoOptions | dict[str, Any] | None = None,
        music_options: MusicOptions | dict[str, Any] | None = None,
        task_mode: bool | None = None,
        **kwargs,
    ) -> AsyncGenerator[ModelOutput, None]:
        """Generates contents with prompt in streaming mode within this chat session.

        This is a shortcut for `GeminiClient.generate_content_stream(prompt, files, self)`.
        The session's metadata and conversation history are automatically managed.

        Parameters
        ----------
        prompt: `str`
            Text prompt provided by user.
        files: `list[str | Path | bytes | io.BytesIO]`, optional
            List of file paths or byte streams to be attached.
        temporary: `bool`, optional
            If set to `True`, the ongoing conversation will not show up in Gemini history.
            Switching temporary mode within a chat session will clear the previous context
            and create a new chat session under the hood.
        thinking_level: `ThinkingLevel | str`, optional
            Reasoning depth: `"low"`, `"medium"` or `"high"`.
        tool: `MediaTool | str`, optional
            One live tool to enable for this turn: `"image"`, `"video"`,
            `"music"`, `"canvas"`, `"search"`, or `"deep_research"`.
        image_options: `ImageOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="image"`.
        video_options: `VideoOptions | dict`, optional
            Single-select aspect ratio/format options for `tool="video"`.
        music_options: `MusicOptions | dict`, optional
            Single-select duration/vocals/genre options for `tool="music"`.
        task_mode: `bool | None`, optional
            Run in Tasks mode; defaults to the session's current task
            mode after it has been enabled once.
        kwargs: `dict`, optional
            Additional arguments passed to the streaming request.

        Yields
        ------
        :class:`ModelOutput`
            Partial output data containing text deltas.

        """
        async for output in self.geminiclient.generate_content_stream(
            prompt=prompt,
            files=files,
            model=self.model,
            skills=self.geminiclient._combined_skill_ids(self.skills, skills),
            chat=self,
            temporary=temporary,
            thinking_level=thinking_level,
            tool=tool,
            image_options=image_options,
            video_options=video_options,
            music_options=music_options,
            task_mode=self._task_mode if task_mode is None else task_mode,
            **kwargs,
        ):
            yield output

    def choose_candidate(self, index: int) -> ModelOutput:
        """Choose a candidate from the last `ModelOutput` to control the ongoing conversation flow.

        Parameters
        ----------
        index: `int`
            Index of the candidate to choose, starting from 0.

        Returns
        -------
        :class:`ModelOutput`
            Output data of the chosen candidate.

        Raises
        ------
        `ValueError`
            If no previous output data found in this chat session, or if index exceeds the number of candidates in last model output.

        """
        if not self.last_output:
            raise ValueError("No previous output data found in this chat session.")

        if index >= len(self.last_output.candidates):
            raise ValueError(
                f"Index {index} exceeds the number of candidates in last model output."
            )

        self.last_output.chosen = index
        self.rcid = self.last_output.rcid
        return self.last_output

    async def read_history(self, limit: int = 10) -> ChatHistory | None:
        """Fetch the conversation history for this session.

        Parameters
        ----------
        limit: `int`, optional
            The maximum number of turns to fetch, by default 10.

        Returns
        -------
        :class:`ChatHistory` | None
            The conversation history, or None if reading failed or cid is missing.

        """
        if not self.cid:
            return None

        return await self.geminiclient.read_chat(self.cid, limit=limit)

    async def get_goal(self) -> TaskGoal | None:
        """Fetch the Tasks/Remy goal for this conversation."""
        if not self.cid:
            return None
        return await self.geminiclient.get_goal(self.cid)

    async def mark_tasks_as_read(self) -> None:
        """Mark Tasks for this conversation as read."""
        if self.cid:
            await self.geminiclient.mark_tasks_as_read(self.cid)

    async def refresh_task_progress(self, limit: int = 10) -> TaskProgress | None:
        """Read the conversation and return the latest task progress payload."""
        history = await self.read_history(limit=limit)
        if not history:
            return None
        for turn in history.turns:
            if turn.role == "model" and turn.model_output and turn.model_output.task_progress:
                return turn.model_output.task_progress
        return None

    @property
    def metadata(self):
        return self.__metadata

    @metadata.setter
    def metadata(self, value: Sequence[str | None]):
        if not isinstance(value, list):
            return

        # Update only non-None elements to preserve existing CID/RID/RCID/Context
        for i, val in enumerate(value):
            if i < 10 and val is not None:
                self.__metadata[i] = val

    @property
    def cid(self):
        return self.__metadata[0]

    @cid.setter
    def cid(self, value: str):
        self.__metadata[0] = value

    @property
    def rid(self):
        return self.__metadata[1]

    @rid.setter
    def rid(self, value: str):
        self.__metadata[1] = value

    @property
    def rcid(self):
        return self.__metadata[2]

    @rcid.setter
    def rcid(self, value: str):
        self.__metadata[2] = value
