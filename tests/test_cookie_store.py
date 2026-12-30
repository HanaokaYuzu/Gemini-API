"""Test shared cookie identity, auth merge, and rotation sync for multi-account clients."""

import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from http.cookiejar import Cookie
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession, Cookies, Response
from curl_cffi.requests.exceptions import Timeout as CurlTimeout

from gemini_webapi import GeminiClient
from gemini_webapi.constants import BROWSER_COOKIE_CACHE_KEY
from gemini_webapi.exceptions import AuthError
from gemini_webapi.utils.cookie_store import (
    SharedCookieSession,
    acquire_shared_cookie_jar,
    bind_session_cookies,
    clone_cookie,
    clone_cookies,
    cookie_updated_at,
    mark_cookie_updated,
    merge_session_cookies,
    peek_shared_cookie_jar,
    release_shared_cookie_jar,
    should_keep_local_cookie,
    wait_shared_cache_persist,
)
from gemini_webapi.utils.get_access_token import (
    InitSession,
    _load_cached_jar,
    _to_jar,
    get_access_token,
)
from gemini_webapi.utils.rotate_1psidts import (
    RotationSettings,
    extract_cookie_value,
    get_cookies_cache_path,
    rotate_1psidts,
    save_cookies,
)


def _init_session(
    jar: Cookies | None = None,
    *,
    base_psid: str | None = "psid",
    cache_key: str | None = None,
) -> InitSession:
    session = MagicMock(spec=AsyncSession)
    session.cookies = Cookies(jar) if jar is not None else Cookies()
    session.close = AsyncMock()
    return InitSession(
        access_token="token",
        build_label="build",
        session_id="session",
        language="vi",
        push_id="push",
        server_token="server-token",
        api_key="api-key",
        client_pctx="pctx",
        skill_push_id="feeds/skill",
        model_slugs=["gemini-hydrogen"],
        obfuscated_gaia_id="100993285818414993121",
        process_session_base_url="https://geminiweb-pa.clients6.google.com",
        upload_base_url="https://push.clients6.google.com/upload/",
        rotation_settings=RotationSettings(
            page_url="https://accounts.google.com/RotateCookiesPage",
            og_pid=658,
            rot=3,
            exp_id=0,
        ),
        client=session,
        cookie_source="Base cookies",
        base_psid=base_psid,
        cache_key=cache_key,
        is_viewer_logged_in=True,
    )


def _rotation_page() -> MagicMock:
    response = MagicMock(spec=Response)
    response.status_code = 200
    response.http_version = 2
    response.text = "<script>init('token', 658.0 , 0.0 , 0.0 , 600.0 )</script>"
    response.raise_for_status = MagicMock()
    return response


def _gemini_init_response() -> MagicMock:
    response = MagicMock(spec=Response)
    response.url = "https://gemini.google.com/app"
    response.status_code = 200
    response.http_version = 2
    response.text = '"SNlM0e":"token"'
    response.raise_for_status = MagicMock()
    return response


class TestSharedCookieJar(unittest.IsolatedAsyncioTestCase):
    async def test_bind_real_async_session_uses_same_jar_object(self):
        jar = Cookies()
        jar.set("SIDCC", "shared", domain=".google.com", secure=True)
        session = AsyncSession()
        try:
            bind_session_cookies(session, jar)
            assert session.cookies is jar
            session.cookies.set("SIDCC", "updated", domain=".google.com", secure=True)
            assert extract_cookie_value(jar, "SIDCC") == "updated"
        finally:
            await session.close()

    async def test_shared_sessions_overlap_requests_and_commit_in_response_order(self):
        jar = Cookies()
        jar.set("NID", "start", domain=".google.com", secure=True)
        session1 = SharedCookieSession()
        session2 = SharedCookieSession()
        bind_session_cookies(session1, jar)
        bind_session_cookies(session2, jar)

        started: list[tuple[str, str | None]] = []
        finished: list[str] = []
        active = 0
        max_active = 0

        async def fake_request(
            target: SharedCookieSession, method: str, url: str, **kwargs: object
        ) -> MagicMock:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                started.append((url, extract_cookie_value(target.cookies, "NID")))
                await asyncio.sleep(0.05 if url == "A" else 0.01)
                target.cookies.set("NID", f"after-{url}", domain=".google.com", secure=True)
                mark_cookie_updated(jar, ("NID", "google.com", "/"))
                finished.append(url)
                return MagicMock()
            finally:
                active -= 1

        try:
            with patch("curl_cffi.requests.AsyncSession.request", new=fake_request):
                await asyncio.gather(session1.get("A"), session2.get("B"))
        finally:
            await session1.close()
            await session2.close()

        # Both requests are in flight together, like browser tabs.
        assert max_active == 2
        assert [value for _, value in started] == ["start", "start"]
        # Set-Cookie changes commit as responses arrive: B completes first, A last.
        assert finished == ["B", "A"]
        assert extract_cookie_value(jar, "NID") == "after-A"
        assert cookie_updated_at(jar, ("NID", "google.com", "/")) > 0

    async def test_timed_out_shared_request_does_not_block_or_rollback_other_client(self):
        jar = Cookies()
        jar.set("NID", "start", domain=".google.com", secure=True)
        session1 = SharedCookieSession()
        session2 = SharedCookieSession()
        bind_session_cookies(session1, jar)
        bind_session_cookies(session2, jar)
        active = 0
        max_active = 0

        async def fake_request(
            target: SharedCookieSession, method: str, url: str, **kwargs: object
        ) -> MagicMock:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                if url == "timeout":
                    target.cookies.set(
                        "NID", "partial-before-timeout", domain=".google.com", secure=True
                    )
                    await asyncio.sleep(0.05)
                    raise CurlTimeout("timed out")
                await asyncio.sleep(0.01)
                target.cookies.set("NID", "from-other-client", domain=".google.com", secure=True)
                mark_cookie_updated(jar, ("NID", "google.com", "/"))
                return MagicMock()
            finally:
                active -= 1

        try:
            with patch("curl_cffi.requests.AsyncSession.request", new=fake_request):
                timed_out, good = await asyncio.gather(
                    session1.get("timeout"),
                    session2.get("good"),
                    return_exceptions=True,
                )
        finally:
            await session1.close()
            await session2.close()

        assert isinstance(timed_out, CurlTimeout)
        assert not isinstance(good, BaseException)
        assert max_active == 2
        # The timeout neither blocked the other client nor rolled back already
        # committed cookies; the later response cookie remains in the shared jar.
        assert extract_cookie_value(jar, "NID") == "from-other-client"
        assert cookie_updated_at(jar, ("NID", "google.com", "/")) > 0

    async def test_response_without_cookie_changes_keeps_concurrent_freshness(self):
        jar = Cookies()
        jar.set("NID", "start", domain=".google.com", secure=True)
        session = SharedCookieSession()
        bind_session_cookies(session, jar)
        parsed = 0

        def fake_parse(self, curl, buffer, header_buffer, default_encoding, discard_cookies):
            nonlocal parsed
            parsed += 1
            if parsed == 1:
                self.cookies.set("NID", "from-response", domain=".google.com", secure=True)
            return MagicMock()

        try:
            with patch.object(AsyncSession, "_parse_response", new=fake_parse):
                session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                committed_at = cookie_updated_at(jar, ("NID", "google.com", "/"))
                assert committed_at > 0
                mark_cookie_updated(jar, ("NID", "google.com", "/"), 111.0)
                session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                assert cookie_updated_at(jar, ("NID", "google.com", "/")) == 111.0
        finally:
            await session.close()

    async def test_shared_invalid_cookies_fallback_to_independent_guest_clients(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            both_entered = asyncio.Event()
            calls = 0

            async def guest_fallback(base_cookies, **kwargs):
                nonlocal calls
                calls += 1
                current = calls
                if calls == 1:
                    await both_entered.wait()
                else:
                    both_entered.set()
                session = _init_session(base_psid=None)._replace(cookie_source="Guest")
                session.client.cookies = Cookies()
                session.client.cookies.set(
                    "SIDCC", f"guest-{current}", domain=".google.com", secure=True
                )
                return session

            client1 = GeminiClient(cookies="__Secure-1PSID=invalid-psid; SIDCC=bad")
            client2 = GeminiClient(cookies="__Secure-1PSID=invalid-psid; SIDCC=bad", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=guest_fallback),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await asyncio.gather(
                    client1.init(auto_refresh=False),
                    client2.init(auto_refresh=False),
                )

            assert client1._cookie_source == "Guest"
            assert client2._cookie_source == "Guest"
            assert client1._base_psid is None
            assert client2._base_psid is None
            assert client1._cache_key is None
            assert client2._cache_key is None
            assert client1._shared_cookie_identity is None
            assert client2._shared_cookie_identity is None
            assert client1.cookies is not client2.cookies
            assert {
                extract_cookie_value(client1.cookies, "SIDCC"),
                extract_cookie_value(client2.cookies, "SIDCC"),
            } == {"guest-1", "guest-2"}
            assert peek_shared_cookie_jar("invalid-psid") is None

            await client1.close()
            await client2.close()
            cache_file = get_cookies_cache_path(base_psid="invalid-psid")
            assert cache_file is not None
            assert not cache_file.exists()

    async def test_clients_with_same_cookie_identity_share_jar(self):
        cookies = "__Secure-1PSID=psid; SIDCC=old"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            auth_calls: list[tuple[Cookies, bool]] = []

            async def fake_get_access_token(
                base_cookies: Cookies,
                *,
                use_cache: bool,
                **kwargs,
            ) -> InitSession:
                auth_calls.append((Cookies(base_cookies), use_cache))
                jar = Cookies(base_cookies)
                jar.set("SIDCC", "from-auth-response", domain=".google.com", secure=True)
                return _init_session(jar)

            client1 = GeminiClient(cookies=cookies)
            client2 = GeminiClient(cookies=cookies, authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client1.init(auto_refresh=False)
                await client2.init(auto_refresh=False)

            assert auth_calls[0][1] is True
            assert auth_calls[1][1] is False
            assert extract_cookie_value(auth_calls[1][0], "SIDCC") == "from-auth-response"
            assert client1.cookies is client2.cookies
            assert extract_cookie_value(client1.cookies, "SIDCC") == "from-auth-response"

            # Any response cookie update through one client is immediately visible to the other.
            assert client2.client is not None
            client2.client.cookies.set("SIDCC", "next-query", domain=".google.com", secure=True)
            assert extract_cookie_value(client1.cookies, "SIDCC") == "next-query"

            # Swapping cookies on one client detaches it instead of mutating the shared jar.
            assert client1.client is not None
            old_shared = client1.client.cookies
            client2.cookies = {"__Secure-1PSID": "other-psid"}
            assert client2.client.cookies is not old_shared
            assert extract_cookie_value(client1.cookies, "__Secure-1PSID") == "psid"
            await client1.close()
            await client2.close()

    async def test_live_shared_init_commits_directly_into_shared_jar(self):
        jar = Cookies()
        jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        jar.set("NID", "start", domain=".google.com", secure=True)
        base = clone_cookies(jar)
        response = MagicMock(spec=Response)
        response.url = "https://gemini.google.com/app"
        response.status_code = 200
        response.http_version = 2
        response.text = '"SNlM0e":"token"'
        response.raise_for_status = MagicMock()
        entered = asyncio.Event()
        release = asyncio.Event()
        observed: list[str | None] = []

        async def fake_get(target, url, **kwargs):
            observed.append(extract_cookie_value(target.cookies, "NID"))
            entered.set()
            await release.wait()
            target.cookies.set("NID", "from-init-response", domain=".google.com", secure=True)
            mark_cookie_updated(target.cookies, ("NID", "google.com", "/"), 222.0)
            return response

        session: InitSession | None = None
        try:
            with patch.object(AsyncSession, "get", new=fake_get):
                task = asyncio.create_task(get_access_token(base, use_cache=False, live_jar=jar))
                await entered.wait()
                jar.set("NID", "from-other-request", domain=".google.com", secure=True)
                mark_cookie_updated(jar, ("NID", "google.com", "/"), 111.0)
                release.set()
                session = await task
        finally:
            if session is not None:
                await session.client.close()

        assert session is not None
        assert session.cookie_source == "Shared live jar"
        assert observed == ["start"]
        assert session.client.cookies is jar
        assert extract_cookie_value(jar, "NID") == "from-init-response"
        assert cookie_updated_at(jar, ("NID", "google.com", "/")) == 222.0

    async def test_live_jar_auth_failure_falls_back_to_private_guest_session(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "invalid-psid", domain=".google.com", secure=True)
            base = clone_cookies(jar)
            signin = MagicMock(spec=Response)
            signin.url = "https://accounts.google.com/signin"
            signin.status_code = 200
            signin.http_version = 2
            signin.text = ""
            signin.raise_for_status = MagicMock()
            preflight = MagicMock(spec=Response)
            preflight.status_code = 200
            preflight.http_version = 2
            guest = MagicMock(spec=Response)
            guest.url = "https://gemini.google.com/app"
            guest.status_code = 200
            guest.http_version = 2
            guest.text = '"cfb2h":"guest-build"'
            guest.raise_for_status = MagicMock()

            async def fake_get(target, url, **kwargs):
                if "gemini.google.com" in url:
                    return signin
                target.cookies.set("NID", "preflight", domain=".google.com", secure=True)
                return preflight

            async def fake_send_request(target, cookies, **kwargs):
                if extract_cookie_value(cookies, "__Secure-1PSID"):
                    return signin
                return guest

            session: InitSession | None = None
            try:
                with (
                    patch.object(AsyncSession, "get", new=fake_get),
                    patch(
                        "gemini_webapi.utils.get_access_token._send_request",
                        AsyncMock(side_effect=fake_send_request),
                    ),
                    patch(
                        "gemini_webapi.utils.get_access_token.load_browser_cookies",
                        return_value={},
                    ),
                ):
                    session = await get_access_token(base, use_cache=False, live_jar=jar)
            finally:
                if session is not None:
                    await session.client.close()

            assert session is not None
            assert session.cookie_source == "Guest"
            assert session.client.cookies is not jar
            assert extract_cookie_value(session.client.cookies, "NID") == "preflight"
            assert extract_cookie_value(jar, "__Secure-1PSID") == "invalid-psid"
            assert extract_cookie_value(jar, "NID") is None

    async def test_close_during_init_reacquires_shared_jar(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            entered = asyncio.Event()
            release = asyncio.Event()

            async def fake_get_access_token(base_cookies, **kwargs):
                entered.set()
                await release.wait()
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client = GeminiClient(cookies="__Secure-1PSID=psid")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                task = asyncio.create_task(client.init(auto_refresh=False))
                await entered.wait()
                await client.close()
                assert peek_shared_cookie_jar("psid") is None
                release.set()
                await task

            assert client.client is not None
            assert client._shared_cookie_identity == "psid"
            assert peek_shared_cookie_jar("psid") is client.cookies
            await client.close()
            assert peek_shared_cookie_jar("psid") is None

    async def test_cancelled_init_releases_early_shared_jar_ref(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            entered = asyncio.Event()
            calls = 0

            async def fake_get_access_token(base_cookies, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    entered.set()
                    await asyncio.Future()
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client1 = GeminiClient(cookies="__Secure-1PSID=psid")
            client2 = GeminiClient(cookies="__Secure-1PSID=psid", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client1.init(auto_refresh=False)
                task = asyncio.create_task(client2.init(auto_refresh=False))
                await entered.wait()
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                else:
                    raise AssertionError("init task was not cancelled")
                assert client2._shared_cookie_identity is None
                await client1.close()

            assert peek_shared_cookie_jar("psid") is None

    async def test_guest_client_persists_explicit_cookie_replacement_on_close(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            guest_session = _init_session(base_psid=None)._replace(cookie_source="Guest")
            guest_session.client.cookies = Cookies()
            guest = GeminiClient()
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(return_value=guest_session),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await guest.init(auto_refresh=False)

            guest.cookies = {
                "__Secure-1PSID": "new-psid",
                "__Secure-1PSIDTS": "new-ts",
            }
            assert guest._cookie_source == ""
            await guest.close()

            cache_file = get_cookies_cache_path(base_psid="new-psid")
            assert cache_file is not None
            assert cache_file.is_file()
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
            assert values["__Secure-1PSID"] == "new-psid"
            assert values["__Secure-1PSIDTS"] == "new-ts"

    async def test_nonvolatile_response_change_writes_cache_through(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            seed = Cookies()
            seed.set("__Secure-1PSID", "psid-wt", domain=".google.com", secure=True)
            jar = acquire_shared_cookie_jar("psid-wt", seed=seed)
            jar.__dict__["_gemini_cache_identity"] = "psid-wt"
            session = SharedCookieSession()
            bind_session_cookies(session, jar)

            def fake_parse(self, curl, buffer, header_buffer, default_encoding, discard_cookies):
                self.cookies.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return MagicMock()

            try:
                with patch.object(AsyncSession, "_parse_response", new=fake_parse):
                    session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                await asyncio.to_thread(wait_shared_cache_persist)
                cache_file = get_cookies_cache_path(base_psid="psid-wt")
                assert cache_file is not None
                assert cache_file.is_file()
                saved = json.loads(cache_file.read_text(encoding="utf-8"))
                values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
                assert values["__Secure-1PSIDTS"] == "new-ts"
            finally:
                await session.close()
                release_shared_cookie_jar("psid-wt", jar)

    async def test_write_through_preserves_fifo_and_deletes_cache_entry(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            seed = Cookies()
            seed.set("__Secure-1PSID", "psid-fifo", domain=".google.com", secure=True)
            seed.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            save_cookies(seed, base_psid="psid-fifo")
            jar = acquire_shared_cookie_jar("psid-fifo", seed=seed)
            jar.__dict__["_gemini_cache_identity"] = "psid-fifo"
            session = SharedCookieSession()
            bind_session_cookies(session, jar)
            counter = 0

            def fake_parse(self, curl, buffer, header_buffer, default_encoding, discard_cookies):
                nonlocal counter
                counter += 1
                if counter == 3:
                    jar.delete("__Secure-1PSIDTS")
                else:
                    self.cookies.set(
                        "__Secure-1PSIDTS", f"ts-{counter}", domain=".google.com", secure=True
                    )
                return MagicMock()

            async def read_cache_values() -> dict[str, str]:
                cache_file = get_cookies_cache_path(base_psid="psid-fifo")
                assert cache_file is not None
                saved = json.loads(cache_file.read_text(encoding="utf-8"))
                return {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}

            try:
                with patch.object(AsyncSession, "_parse_response", new=fake_parse):
                    session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                    await asyncio.to_thread(wait_shared_cache_persist)
                    assert (await read_cache_values())["__Secure-1PSIDTS"] == "ts-1"
                    session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                    await asyncio.to_thread(wait_shared_cache_persist)
                    assert (await read_cache_values())["__Secure-1PSIDTS"] == "ts-2"
                    session._parse_response(MagicMock(), MagicMock(), MagicMock(), "utf-8", False)
                    await asyncio.to_thread(wait_shared_cache_persist)
                    assert "__Secure-1PSIDTS" not in await read_cache_values()
            finally:
                await session.close()
                release_shared_cookie_jar("psid-fifo", jar)

    async def test_clients_with_independent_base_cookies_have_independent_jars(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):

            async def fake_get_access_token(base_cookies, **kwargs):
                psid = extract_cookie_value(base_cookies, "__Secure-1PSID")
                session = _init_session(base_psid=psid)
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client1 = GeminiClient(cookies="__Secure-1PSID=psid-one; SIDCC=one")
            client2 = GeminiClient(cookies="__Secure-1PSID=psid-two; SIDCC=two", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await asyncio.gather(
                    client1.init(auto_refresh=False),
                    client2.init(auto_refresh=False),
                )

            assert client1.cookies is not client2.cookies
            assert extract_cookie_value(client1.cookies, "__Secure-1PSID") == "psid-one"
            assert extract_cookie_value(client2.cookies, "__Secure-1PSID") == "psid-two"
            client2.cookies.set("NID", "only-client2", domain=".google.com", secure=True)
            assert extract_cookie_value(client1.cookies, "NID") is None
            client1.cookies.set("SIDCC", "one-updated", domain=".google.com", secure=True)
            assert extract_cookie_value(client2.cookies, "SIDCC") == "two"

            await client1.close()
            assert extract_cookie_value(client2.cookies, "__Secure-1PSID") == "psid-two"
            await client2.close()

    async def test_shared_jar_survives_last_client_close_during_init(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            init_started = asyncio.Event()
            release_init = asyncio.Event()
            calls = 0

            async def fake_get_access_token(base_cookies, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    init_started.set()
                    await release_init.wait()
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client1 = GeminiClient(cookies="__Secure-1PSID=psid")
            client2 = GeminiClient(cookies="__Secure-1PSID=psid", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client1.init(auto_refresh=False)
                second_init = asyncio.create_task(client2.init(auto_refresh=False))
                await init_started.wait()
                client1.cookies.set("NID", "from-client1", domain=".google.com", secure=True)
                await client1.close()
                release_init.set()
                await second_init

            assert extract_cookie_value(client2.cookies, "NID") == "from-client1"
            await client2.close()

    async def test_merge_preserves_concurrent_shared_update_and_adds_auth_changes(self):
        shared = Cookies()
        shared.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        shared.set("SIDCC", "base", domain=".google.com", secure=True)
        base = Cookies(shared)

        session_jar = Cookies(shared)
        session_jar.set("SIDCC", "from-auth", domain=".google.com", secure=True)
        session_jar.set("__Secure-1PSIDTS", "from-auth-ts", domain=".google.com", secure=True)

        # Another client updates the volatile cookie while auth is in flight.
        shared.set("SIDCC", "concurrent", domain=".google.com", secure=True)

        changed = merge_session_cookies(shared, session_jar, base)

        assert changed is True
        assert extract_cookie_value(shared, "SIDCC") == "concurrent"
        assert extract_cookie_value(shared, "__Secure-1PSIDTS") == "from-auth-ts"

    async def test_get_access_token_can_skip_stale_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "cached-ts", domain=".google.com", secure=True)
            save_cookies(cached, base_psid="psid")

            response = MagicMock(spec=Response)
            response.url = "https://gemini.google.com/app"
            response.status_code = 200
            response.http_version = 2
            response.text = '"SNlM0e":"token"'
            response.raise_for_status = MagicMock()

            with patch(
                "gemini_webapi.utils.get_access_token._send_request",
                AsyncMock(return_value=response),
            ) as send:
                session = await get_access_token(
                    {"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "base-ts"},
                    use_cache=False,
                )
                try:
                    sent_jar = send.call_args.args[1]
                    assert extract_cookie_value(sent_jar, "__Secure-1PSIDTS") == "base-ts"
                finally:
                    await session.client.close()


class TestSharedRotationSync(unittest.IsolatedAsyncioTestCase):
    async def test_skip_sync_does_not_revert_fresh_volatile_cookies(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            jar.set("SIDCC", "old-cc", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                jar.set("SIDCC", "rotation-cc", domain=".google.com", secure=True)
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            await rotate_1psidts(session, base_psid="psid")

            # Subsequent normal responses rotate volatile cookies ahead of the saved cache.
            jar.set("SIDCC", "fresh-query-cc", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDCC", "fresh-1pcc", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "stale-local-ts", domain=".google.com", secure=True)

            cookie, remaining = await rotate_1psidts(session, base_psid="psid")
            assert cookie == "new-ts"
            assert remaining is not None
            assert extract_cookie_value(jar, "SIDCC") == "fresh-query-cc"
            assert extract_cookie_value(jar, "__Secure-1PSIDCC") == "fresh-1pcc"
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"
            assert session.post.await_count == 1

    async def test_two_sessions_sharing_jar_rotate_once_and_share_result(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return response

            session1 = MagicMock(spec=AsyncSession)
            session1.cookies = jar
            session1.get = AsyncMock(return_value=_rotation_page())
            session1.post = AsyncMock(side_effect=fake_post)

            session2 = MagicMock(spec=AsyncSession)
            session2.cookies = jar
            session2.get = AsyncMock(return_value=_rotation_page())
            session2.post = AsyncMock(return_value=response)

            first_cookie, first_interval = await rotate_1psidts(session1, base_psid="psid")
            second_cookie, second_remaining = await rotate_1psidts(session2, base_psid="psid")

            assert first_cookie == "new-ts"
            assert first_interval == 600.0
            assert second_cookie == "new-ts"
            assert second_remaining is not None
            assert session1.post.await_count == 1
            assert session2.post.await_count == 0
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"

    async def test_rotation_context_timeout_persists_backoff_for_restarts(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(side_effect=CurlTimeout("context timed out"))
            session.post = AsyncMock()
            started_at = time.time()
            raised: CurlTimeout | None = None
            try:
                await rotate_1psidts(session, base_psid="psid")
            except CurlTimeout as exc:
                raised = exc
            assert raised is not None
            session.post.assert_not_awaited()
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert saved["rotation_interval"] == 1200.0
            assert started_at + 1190 <= saved["next_rotation_at"] <= time.time() + 1200

            restarted = MagicMock(spec=AsyncSession)
            restarted.cookies = jar
            restarted.get = AsyncMock(return_value=_rotation_page())
            restarted.post = AsyncMock()
            cookie, remaining = await rotate_1psidts(restarted, base_psid="psid")
            assert cookie == "old-ts"
            assert remaining is not None
            assert remaining > 1000
            restarted.post.assert_not_awaited()

    async def test_failed_rotation_does_not_overwrite_newer_cache_entry(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            fresh = Cookies()
            fresh.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            fresh.set("__Secure-1PSIDTS", "fresh-ts", domain=".google.com", secure=True)
            save_cookies(fresh, base_psid="psid")
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            old_time = time.time() - 120
            os.utime(cache_file, (old_time, old_time))

            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "stale-ts", domain=".google.com", secure=True)
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=CurlTimeout("rotation timed out"))
            cookie, interval = await rotate_1psidts(session, base_psid="psid")
            assert cookie == "stale-ts"
            assert interval == 1200.0

            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
            assert values["__Secure-1PSIDTS"] == "fresh-ts"

    async def test_rotation_network_timeout_persists_backoff_and_retries_later(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            success = MagicMock(spec=Response)
            success.status_code = 200
            success.http_version = 2
            success.text = ')]}\'\n[["identity.hfcr",600]]'
            success.raise_for_status = MagicMock()
            post_attempts = 0

            async def fake_post(**kwargs):
                nonlocal post_attempts
                post_attempts += 1
                if post_attempts == 1:
                    raise CurlTimeout("rotation timed out")
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return success

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)
            started_at = time.time()

            cookie, interval = await rotate_1psidts(session, base_psid="psid")
            assert cookie == "old-ts"
            assert interval == 1200.0
            assert post_attempts == 1
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert saved["rotation_interval"] == 1200.0
            assert started_at + 1190 <= saved["next_rotation_at"] <= time.time() + 1200

            cookie, remaining = await rotate_1psidts(session, base_psid="psid")
            assert cookie == "old-ts"
            assert remaining is not None
            assert remaining > 1000
            assert post_attempts == 1

            with patch(
                "gemini_webapi.utils.rotate_1psidts.time.time",
                return_value=started_at + 1300,
            ):
                cookie, interval = await rotate_1psidts(session, base_psid="psid")
            assert cookie == "new-ts"
            assert interval == 600.0
            assert post_attempts == 2

    async def test_rotation_skip_keeps_fresher_auth_cookie_from_init(self):
        from gemini_webapi.utils.cookie_store import mark_auth_cookies_updated

        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set("__Secure-1PSIDTS", "cache-ts", domain=".google.com", secure=True)
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            await rotate_1psidts(session, base_psid="psid")

            time.sleep(0.01)
            jar.set("__Secure-1PSIDTS", "init-fresh-ts", domain=".google.com", secure=True)
            mark_auth_cookies_updated(jar)
            cookie, _ = await rotate_1psidts(session, base_psid="psid")

            assert cookie == "init-fresh-ts"
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "init-fresh-ts"
            assert session.post.await_count == 1

    async def test_rotation_skip_preserves_cached_expiry_and_metadata(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            expiry = int(time.time() + 3600)
            request_settings = RotationSettings(
                page_url="https://accounts.google.com/RotateCookiesPage",
                og_pid=658,
                rot=3,
                exp_id=0,
            )
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set(
                    "__Secure-1PSIDTS",
                    "new-ts",
                    domain=".google.com",
                    secure=True,
                )
                cookie = next(c for c in jar.jar if c.name == "__Secure-1PSIDTS")
                cookie.expires = expiry
                cookie.discard = False
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            await rotate_1psidts(session, base_psid="psid", rotation_settings=request_settings)
            jar.set("__Secure-1PSIDTS", "stale-ts", domain=".google.com", secure=True)
            await rotate_1psidts(session, base_psid="psid", rotation_settings=request_settings)

            cookie = next(c for c in jar.jar if c.name == "__Secure-1PSIDTS")
            assert cookie.value == "new-ts"
            assert cookie.expires == expiry

            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            assert data["rotated_cookies"] == ["__Secure-1PSIDTS"]

    async def test_rotation_only_applies_cookies_changed_by_rotation_response(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            jar.set("NID", "old-nid", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            await rotate_1psidts(session, base_psid="psid")
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            for cookie in data["cookies"]:
                if cookie["name"] == "NID":
                    cookie["value"] = "cache-nid"
            cache_file.write_text(json.dumps(data), encoding="utf-8")

            jar.set("__Secure-1PSIDTS", "stale-ts", domain=".google.com", secure=True)
            await rotate_1psidts(session, base_psid="psid")

            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"
            assert extract_cookie_value(jar, "NID") == "old-nid"

    async def test_concurrent_rotations_from_two_sessions_share_single_flight(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()
            post_count = 0

            async def fake_post(**kwargs):
                nonlocal post_count
                post_count += 1
                await asyncio.sleep(0.05)
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return response

            session1 = MagicMock(spec=AsyncSession)
            session1.cookies = jar
            session1.get = AsyncMock(return_value=_rotation_page())
            session1.post = AsyncMock(side_effect=fake_post)
            session2 = MagicMock(spec=AsyncSession)
            session2.cookies = jar
            session2.get = AsyncMock(return_value=_rotation_page())
            session2.post = AsyncMock(side_effect=fake_post)

            await asyncio.gather(
                rotate_1psidts(session1, base_psid="psid"),
                rotate_1psidts(session2, base_psid="psid"),
            )

            assert post_count == 1
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"


class TestCookieMetadataAndLifecycle(unittest.IsolatedAsyncioTestCase):
    def test_merge_does_not_revert_concurrent_inplace_shared_update(self):
        shared = Cookies()
        shared.set("SIDCC", "old", domain=".google.com", secure=True)
        base = clone_cookies(shared)
        session = Cookies()
        session.set("SIDCC", "old", domain=".google.com", secure=True)

        live_cookie = next(c for c in shared.jar if c.name == "SIDCC")
        live_cookie.value = "new-from-other-client"

        changed = merge_session_cookies(shared, session, base)

        assert changed is False
        assert extract_cookie_value(shared, "SIDCC") == "new-from-other-client"

    def test_host_only_and_domain_cookies_remain_distinct_in_merge(self):
        shared = Cookies()
        host = Cookie(
            version=0,
            name="DUP",
            value="host",
            port=None,
            port_specified=False,
            domain="google.com",
            domain_specified=False,
            domain_initial_dot=False,
            path="/",
            path_specified=True,
            secure=True,
            expires=None,
            discard=True,
            comment=None,
            comment_url=None,
            rest={"HttpOnly": ""},
            rfc2109=False,
        )
        domain = clone_cookie(host)
        domain.value = "domain"
        domain.domain = ".google.com"
        domain.domain_specified = True
        domain.domain_initial_dot = True
        shared.jar.set_cookie(host)
        shared.jar.set_cookie(domain)
        base = clone_cookies(shared)
        session = clone_cookies(shared)
        for cookie in session.jar:
            if cookie.name == "DUP" and cookie.domain == ".google.com":
                cookie.value = "domain-new"

        assert merge_session_cookies(shared, session, base) is True
        values = {(cookie.domain, cookie.value) for cookie in shared.jar if cookie.name == "DUP"}
        assert values == {("google.com", "host"), (".google.com", "domain-new")}

    def test_empty_value_cookie_is_preserved_in_clone_cache_and_header(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            jar = Cookies()
            jar.jar.set_cookie(
                Cookie(
                    version=0,
                    name="EMPTY",
                    value="",
                    port=None,
                    port_specified=False,
                    domain=".google.com",
                    domain_specified=True,
                    domain_initial_dot=True,
                    path="/",
                    path_specified=True,
                    secure=True,
                    expires=None,
                    discard=True,
                    comment=None,
                    comment_url=None,
                    rest={"HttpOnly": ""},
                    rfc2109=False,
                )
            )
            cloned = clone_cookies(jar)
            assert extract_cookie_value(cloned, "EMPTY") == ""
            assert extract_cookie_value(_to_jar(jar), "EMPTY") == ""
            assert GeminiClient._google_values_from_jar(cloned)["EMPTY"] == ""
            save_cookies(jar, base_psid="empty-test")
            cache_file = get_cookies_cache_path(base_psid="empty-test")
            assert cache_file is not None
            loaded = _load_cached_jar(cache_file)
            assert loaded is not None
            assert extract_cookie_value(loaded, "EMPTY") == ""

    async def test_explicit_cookies_without_psid_skip_browser_cache_and_browser(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "cached-psid", domain=".google.com", secure=True)
            cached.set("SIDCC", "cached", domain=".google.com", secure=True)
            save_cookies(cached, cache_key=BROWSER_COOKIE_CACHE_KEY)
            rejected = MagicMock(spec=Response)
            rejected.url = "https://accounts.google.com/signin"
            rejected.status_code = 200
            rejected.http_version = 2
            rejected.text = ""
            rejected.raise_for_status = MagicMock()
            preflight = MagicMock(spec=Response)
            preflight.status_code = 503
            preflight.http_version = 2
            preflight.text = ""

            with (
                patch(
                    "gemini_webapi.utils.get_access_token._send_request",
                    AsyncMock(return_value=rejected),
                ) as send,
                patch(
                    "gemini_webapi.utils.get_access_token.load_browser_cookies",
                    side_effect=AssertionError("browser cookies must be skipped"),
                ),
                patch.object(AsyncSession, "get", AsyncMock(return_value=preflight)),
            ):
                raised: AuthError | None = None
                try:
                    await get_access_token({"SIDCC": "explicit"}, use_cache=True)
                except AuthError as exc:
                    raised = exc
            assert raised is not None
            first_sent = send.call_args_list[0].args[1]
            assert extract_cookie_value(first_sent, "SIDCC") == "explicit"
            assert extract_cookie_value(first_sent, "__Secure-1PSID") is None

    def test_to_jar_and_merge_preserve_expiry_http_only_and_metadata(self):
        source = Cookies()
        expiry = int(time.time() + 3600)
        source.jar.set_cookie(
            Cookie(
                version=0,
                name="__Secure-1PSID",
                value="psid",
                port=None,
                port_specified=False,
                domain=".google.com",
                domain_specified=True,
                domain_initial_dot=True,
                path="/",
                path_specified=True,
                secure=True,
                expires=None,
                discard=True,
                comment=None,
                comment_url=None,
                rest={"HttpOnly": ""},
                rfc2109=False,
            )
        )
        source.jar.set_cookie(
            Cookie(
                version=0,
                name="__Secure-1PSIDTS",
                value="old-ts",
                port=None,
                port_specified=False,
                domain=".google.com",
                domain_specified=True,
                domain_initial_dot=True,
                path="/",
                path_specified=True,
                secure=True,
                expires=expiry,
                discard=False,
                comment=None,
                comment_url=None,
                rest={"HttpOnly": ""},
                rfc2109=False,
            )
        )
        normalized = _to_jar(source)
        cookie = next(c for c in normalized.jar if c.name == "__Secure-1PSIDTS")
        assert cookie.expires == expiry
        assert cookie.discard is False
        assert cookie.__dict__["_rest"] == {"HttpOnly": ""}

        shared = clone_cookies(normalized)
        session = clone_cookies(normalized)
        session_cookie = next(c for c in session.jar if c.name == "__Secure-1PSIDTS")
        session_cookie.value = "new-ts"
        changed = merge_session_cookies(shared, session, normalized)
        assert changed is True
        updated = next(c for c in shared.jar if c.name == "__Secure-1PSIDTS")
        assert updated.value == "new-ts"
        assert updated.expires == expiry
        assert updated.__dict__["_rest"] == {"HttpOnly": ""}

    def test_merge_removes_cookie_deleted_from_session(self):
        shared = Cookies()
        shared.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        shared.set("__Secure-1PSIDTS", "ts", domain=".google.com", secure=True)
        base = clone_cookies(shared)
        session = Cookies()
        session.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)

        changed = merge_session_cookies(shared, session, base)

        assert changed is True
        assert extract_cookie_value(shared, "__Secure-1PSIDTS") is None
        assert cookie_updated_at(shared, ("__Secure-1PSIDTS", "google.com", "/")) == 0

    def test_stale_shared_snapshot_does_not_overwrite_newer_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            fresh = Cookies()
            fresh.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            fresh.set("__Secure-1PSIDTS", "fresh-ts", domain=".google.com", secure=True)
            save_cookies(fresh, base_psid="psid")
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            first = json.loads(cache_file.read_text(encoding="utf-8"))
            fresh_updated_at = next(
                c["updated_at"] for c in first["cookies"] if c["name"] == "__Secure-1PSIDTS"
            )

            stale = Cookies()
            stale.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            stale.set("__Secure-1PSIDTS", "stale-mid-ts", domain=".google.com", secure=True)
            mark_cookie_updated(stale, ("__Secure-1PSID", "google.com", "/"), 1.0)
            mark_cookie_updated(stale, ("__Secure-1PSIDTS", "google.com", "/"), 1.0)
            save_cookies(
                stale,
                base_psid="psid",
                previous={"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "init-old-ts"},
            )

            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
            assert values["__Secure-1PSIDTS"] == "fresh-ts"
            saved_updated_at = next(
                c["updated_at"] for c in saved["cookies"] if c["name"] == "__Secure-1PSIDTS"
            )
            assert saved_updated_at == fresh_updated_at

    def test_deleted_cookie_is_removed_from_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            save_cookies(jar, base_psid="psid")

            reduced = Cookies()
            reduced.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            save_cookies(
                reduced,
                base_psid="psid",
                previous={"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "old-ts"},
            )

            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
            assert values == {"__Secure-1PSID": "psid"}

    def test_merge_ignores_guest_fallback_with_different_psid(self):
        shared = Cookies()
        shared.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        shared.set("SIDCC", "live", domain=".google.com", secure=True)
        base = clone_cookies(shared)
        guest = Cookies()
        guest.set("SIDCC", "guest", domain=".google.com", secure=True)

        changed = merge_session_cookies(shared, guest, base)

        assert changed is False
        assert extract_cookie_value(shared, "__Secure-1PSID") == "psid"
        assert extract_cookie_value(shared, "SIDCC") == "live"

    def test_merge_accepts_rotated_psid_from_authenticated_session(self):
        shared = Cookies()
        shared.set("__Secure-1PSID", "old-psid", domain=".google.com", secure=True)
        shared.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
        base = clone_cookies(shared)
        session = clone_cookies(shared)
        session.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
        session.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)

        changed = merge_session_cookies(shared, session, base)

        assert changed is True
        assert extract_cookie_value(shared, "__Secure-1PSID") == "new-psid"
        assert extract_cookie_value(shared, "__Secure-1PSIDTS") == "new-ts"
        assert cookie_updated_at(shared, ("__Secure-1PSID", "google.com", "/")) > 0

    async def test_cookie_setter_clones_caller_jar(self):
        caller = Cookies()
        caller.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        client = GeminiClient()
        client.cookies = caller
        client._cookies.set("SIDCC", "client-only", domain=".google.com", secure=True)
        assert extract_cookie_value(caller, "SIDCC") is None

    async def test_persist_cookie_cache_sends_independent_snapshot(self):
        jar = Cookies()
        jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        jar.set("SIDCC", "before", domain=".google.com", secure=True)
        client = GeminiClient()
        client.client = MagicMock(spec=AsyncSession)
        client.client.cookies = jar
        client._base_psid = "psid"

        captured = {}

        def fake_save(cookies, **kwargs):
            captured["cookies"] = cookies

        with patch("gemini_webapi.client.save_cookies", side_effect=fake_save):
            await client._persist_cookie_cache({})

        snapshot = captured["cookies"]
        assert snapshot is not client.cookies
        assert snapshot is not jar
        jar.set("SIDCC", "after", domain=".google.com", secure=True)
        assert extract_cookie_value(snapshot, "SIDCC") == "before"

    async def test_guest_client_does_not_occupy_browser_shared_jar(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            guest_session = _init_session(base_psid=None, cache_key=None)
            guest_session = guest_session._replace(cookie_source="Guest")
            guest_session.client.cookies.set("SIDCC", "guest", domain=".google.com", secure=True)
            guest = GeminiClient()
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(return_value=guest_session),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await guest.init(auto_refresh=False)

            assert peek_shared_cookie_jar(BROWSER_COOKIE_CACHE_KEY) is None
            await guest.close()

    async def test_explicit_cookies_without_psid_do_not_share_browser_identity(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            calls: list[Cookies] = []

            async def fake_get_access_token(base_cookies, *, use_cache, **kwargs):
                calls.append(Cookies(base_cookies))
                session = _init_session(base_psid=None)
                session.client.cookies = clone_cookies(base_cookies)
                return session

            clients = [
                GeminiClient(cookies="SID=one"),
                GeminiClient(cookies="SID=two"),
            ]
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await clients[0].init(auto_refresh=False)
                await clients[1].init(auto_refresh=False)

            assert calls[1].get("SID") == "two"
            assert clients[0].cookies is not clients[1].cookies
            assert clients[0]._cache_key is None
            assert clients[1]._cache_key is None
            await clients[0].close()
            await clients[1].close()

    async def test_closing_last_client_releases_shared_jar_and_external_ref(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):

            async def fake_get_access_token(base_cookies, **kwargs):
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client = GeminiClient(cookies="__Secure-1PSID=psid")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client.init(auto_refresh=False)

            external_jar = client.cookies
            assert external_jar is not None
            await client.close()
            assert peek_shared_cookie_jar("psid") is None

    async def test_two_authuser_clients_share_jar_and_close_one_keeps_other(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            use_cache_flags: list[bool] = []

            async def fake_get_access_token(base_cookies, *, use_cache, **kwargs):
                use_cache_flags.append(use_cache)
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            c0 = GeminiClient(cookies="__Secure-1PSID=psid", authuser=0)
            c1 = GeminiClient(cookies="__Secure-1PSID=psid", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await c0.init(auto_refresh=False)
                await c1.init(auto_refresh=False)
                assert use_cache_flags == [True, False]
                assert c0.cookies is c1.cookies
                c1.cookies.set("SIDCC", "from-c1", domain=".google.com", secure=True)
                assert extract_cookie_value(c0.cookies, "SIDCC") == "from-c1"
                await c0.close()
                assert extract_cookie_value(c1.cookies, "SIDCC") == "from-c1"
            await c1.close()

    async def test_skip_uses_cached_rotation_after_non_auth_cookie_update(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            cache_file.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "__Secure-1PSID",
                                "value": "psid",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 100,
                            },
                            {
                                "name": "__Secure-1PSIDTS",
                                "value": "rotated-new-ts",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 200,
                            },
                        ],
                        "rotation_interval": 600,
                        "next_rotation_at": time.time() + 500,
                        "rotated_cookies": ["__Secure-1PSIDTS"],
                    }
                ),
                encoding="utf-8",
            )
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "local-old-ts", domain=".google.com", secure=True)
            jar.set("NID", "new-nid", domain=".google.com", secure=True)
            mark_cookie_updated(jar, ("NID", "google.com", "/"), 300)
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock()

            cookie, remaining = await rotate_1psidts(session, base_psid="psid")

            assert cookie == "rotated-new-ts"
            assert remaining is not None
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "rotated-new-ts"
            assert extract_cookie_value(jar, "NID") == "new-nid"
            session.post.assert_not_awaited()

    def test_merge_non_auth_update_does_not_mark_auth_cookie_freshness(self):
        shared = Cookies()
        shared.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
        shared.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
        base = clone_cookies(shared)
        session = clone_cookies(shared)
        session.set("NID", "new-nid", domain=".google.com", secure=True)

        assert merge_session_cookies(shared, session, base) is True
        assert cookie_updated_at(shared, ("NID", "google.com", "/")) > 0
        assert cookie_updated_at(shared, ("__Secure-1PSIDTS", "google.com", "/")) == 0

    def test_should_keep_local_cookie_ignores_expired_local(self):
        jar = Cookies()
        jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
        cookie = next(c for c in jar.jar if c.name == "__Secure-1PSIDTS")
        cookie.expires = 1
        cookie.discard = False
        mark_cookie_updated(jar, ("__Secure-1PSIDTS", "google.com", "/"), 999)
        entry = {
            "name": "__Secure-1PSIDTS",
            "value": "new-ts",
            "domain": ".google.com",
            "path": "/",
            "updated_at": 100,
        }
        assert should_keep_local_cookie(jar, entry) is False

    async def test_init_fresh_explicit_cookies_survive_stale_cache_skip(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            cache_file.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "__Secure-1PSID",
                                "value": "psid",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 100,
                            },
                            {
                                "name": "__Secure-1PSIDTS",
                                "value": "old-cache-ts",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 200,
                            },
                        ],
                        "rotation_interval": 600,
                        "next_rotation_at": time.time() + 500,
                        "rotated_cookies": ["__Secure-1PSIDTS"],
                    }
                ),
                encoding="utf-8",
            )

            async def fake_get_access_token(base_cookies, **kwargs):
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                return session

            client = GeminiClient(cookies="__Secure-1PSID=psid; __Secure-1PSIDTS=fresh-explicit-ts")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client.init(auto_refresh=False)

            assert extract_cookie_value(client.cookies, "__Secure-1PSIDTS") == "fresh-explicit-ts"
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            cache_ts = next(c["value"] for c in data["cookies"] if c["name"] == "__Secure-1PSIDTS")
            assert cache_ts == "fresh-explicit-ts"

            session = MagicMock(spec=AsyncSession)
            session.cookies = client.cookies
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock()
            await rotate_1psidts(session, base_psid="psid")
            assert extract_cookie_value(client.cookies, "__Secure-1PSIDTS") == "fresh-explicit-ts"
            session.post.assert_not_awaited()
            await client.close()

    async def test_rotated_cookies_accumulates_across_rotations(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ')]}\'\n[["identity.hfcr",600]]'
            response.raise_for_status = MagicMock()
            rotation_number = 0

            async def fake_post(**kwargs):
                nonlocal rotation_number
                rotation_number += 1
                if rotation_number == 1:
                    jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                else:
                    jar.set("NID", "new-nid", domain=".google.com", secure=True)
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            await rotate_1psidts(session, base_psid="psid")
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            data["next_rotation_at"] = time.time() - 1
            cache_file.write_text(json.dumps(data), encoding="utf-8")

            await rotate_1psidts(session, base_psid="psid")
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            assert set(data["rotated_cookies"]) == {"__Secure-1PSIDTS", "NID"}

    async def test_rotated_cookie_names_ignore_volatile_cache_metadata(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            cache_file.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "__Secure-1PSID",
                                "value": "psid",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 100,
                            },
                            {
                                "name": "SIDCC",
                                "value": "old-cache-cc",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": None,
                                "updated_at": 200,
                            },
                        ],
                        "rotation_interval": 600,
                        "next_rotation_at": time.time() + 500,
                        "rotated_cookies": ["SIDCC"],
                    }
                ),
                encoding="utf-8",
            )
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            jar.set("SIDCC", "fresh-live-cc", domain=".google.com", secure=True)
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock()

            await rotate_1psidts(session, base_psid="psid")

            assert extract_cookie_value(jar, "SIDCC") == "fresh-live-cc"

    async def test_failed_init_after_acquire_releases_registry_ref(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            init_sessions: list[InitSession] = []

            async def fake_get_access_token(base_cookies, **kwargs):
                session = _init_session(base_psid="psid")
                session.client.cookies = clone_cookies(base_cookies)
                init_sessions.append(session)
                return session

            client = GeminiClient(cookies="__Secure-1PSID=psid")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch(
                    "gemini_webapi.client.merge_session_cookies",
                    side_effect=RuntimeError("merge failed"),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                raised: RuntimeError | None = None
                try:
                    await client.init(auto_refresh=False)
                except RuntimeError as exc:
                    raised = exc
            assert raised is not None
            assert peek_shared_cookie_jar("psid") is None
            assert init_sessions
            close_mock = init_sessions[0].client.close
            assert isinstance(close_mock, AsyncMock)
            assert close_mock.await_count == 1

    async def test_init_applies_rotated_psid_and_persists_under_old_identity(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            seen_base_psids: list[str | None] = []

            async def fake_get_access_token(base_cookies, **kwargs):
                seen_base_psids.append(extract_cookie_value(base_cookies, "__Secure-1PSID"))
                session = _init_session(base_psid="old-psid")
                jar = clone_cookies(base_cookies)
                jar.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                session.client.cookies = jar
                return session

            c0 = GeminiClient(cookies="__Secure-1PSID=old-psid")
            c1 = GeminiClient(cookies="__Secure-1PSID=old-psid", authuser=1)
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_get_access_token),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await c0.init(auto_refresh=False)
                await c1.init(auto_refresh=False)

            assert extract_cookie_value(c0.cookies, "__Secure-1PSID") == "new-psid"
            assert extract_cookie_value(c1.cookies, "__Secure-1PSID") == "new-psid"
            assert c0.cookies is c1.cookies
            assert seen_base_psids == ["old-psid", "new-psid"]
            cache_file = get_cookies_cache_path(base_psid="old-psid")
            assert cache_file is not None
            assert cache_file.is_file()
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {c["name"]: c["value"] for c in data["cookies"]}
            assert values["__Secure-1PSID"] == "new-psid"
            assert values["__Secure-1PSIDTS"] == "new-ts"
            await c0.close()
            await c1.close()

    async def test_declared_base_cookies_reuse_cache_with_rotated_psid(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
            save_cookies(cached, base_psid="old-psid")

            with patch(
                "gemini_webapi.utils.get_access_token._send_request",
                AsyncMock(return_value=_gemini_init_response()),
            ) as send:
                session = await get_access_token(
                    {
                        "__Secure-1PSID": "old-psid",
                        "__Secure-1PSIDTS": "old-ts",
                    }
                )
                try:
                    sent_jar = send.call_args.args[1]
                    assert extract_cookie_value(sent_jar, "__Secure-1PSID") == "new-psid"
                    assert extract_cookie_value(sent_jar, "__Secure-1PSIDTS") == "new-ts"
                    assert session.cookie_source == "Cache (account)"
                    assert session.base_psid == "old-psid"
                finally:
                    await session.client.close()

    async def test_client_init_accepts_rotated_cpsid_from_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
            save_cookies(cached, base_psid="old-psid")

            client = GeminiClient(cookies="__Secure-1PSID=old-psid; __Secure-1PSIDTS=old-ts")

            async def fake_send_request(
                target: AsyncSession, cookies: Cookies | dict, **kwargs: object
            ) -> MagicMock:
                target.cookies.clear()
                if isinstance(cookies, Cookies):
                    target.cookies.update(cookies)
                return _gemini_init_response()

            with (
                patch(
                    "gemini_webapi.utils.get_access_token._send_request",
                    side_effect=fake_send_request,
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await client.init(auto_refresh=False)

            assert client._base_psid == "old-psid"
            assert extract_cookie_value(client.cookies, "__Secure-1PSID") == "new-psid"
            assert extract_cookie_value(client.cookies, "__Secure-1PSIDTS") == "new-ts"
            cache_file = get_cookies_cache_path(base_psid="old-psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {c["name"]: c["value"] for c in data["cookies"]}
            assert values["__Secure-1PSID"] == "new-psid"
            assert values["__Secure-1PSIDTS"] == "new-ts"
            await client.close()

    async def test_guest_fallback_does_not_overwrite_existing_shared_jar(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):

            async def fake_auth(base_cookies, **kwargs):
                session = _init_session(base_psid="old-psid")
                session.client.cookies = clone_cookies(base_cookies)
                session.client.cookies.set(
                    "__Secure-1PSIDTS", "updated-ts", domain=".google.com", secure=True
                )
                return session

            c1 = GeminiClient(cookies="__Secure-1PSID=old-psid; __Secure-1PSIDTS=old-ts")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(side_effect=fake_auth),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await c1.init(auto_refresh=False)

            guest_session = _init_session(base_psid=None)
            guest_session = guest_session._replace(cookie_source="Guest")
            guest_session.client.cookies = Cookies()
            guest_session.client.cookies.set(
                "SIDCC", "guest-only", domain=".google.com", secure=True
            )
            c2 = GeminiClient(cookies="__Secure-1PSID=old-psid")
            with (
                patch(
                    "gemini_webapi.client.get_access_token",
                    AsyncMock(return_value=guest_session),
                ),
                patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
            ):
                await c2.init(auto_refresh=False)

            assert c2.cookies is not c1.cookies
            assert extract_cookie_value(c2.cookies, "SIDCC") == "guest-only"
            assert extract_cookie_value(c1.cookies, "__Secure-1PSID") == "old-psid"
            assert extract_cookie_value(c1.cookies, "__Secure-1PSIDTS") == "updated-ts"
            assert extract_cookie_value(c1.cookies, "SIDCC") is None
            assert c2._base_psid is None
            assert c2._cache_key is None
            assert c2._shared_cookie_identity is None
            await c1.close()
            await c2.close()

            cache_file = get_cookies_cache_path(base_psid="old-psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {c["name"]: c["value"] for c in data["cookies"]}
            assert values["__Secure-1PSID"] == "old-psid"
            assert values["__Secure-1PSIDTS"] == "updated-ts"
            assert "SIDCC" not in values

    async def test_rotation_skip_applies_rotated_psid_saved_outside_rotation_response(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            old = Cookies()
            old.set("__Secure-1PSID", "old-psid", domain=".google.com", secure=True)
            old.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            old.set("NID", "same-nid", domain=".google.com", secure=True)
            save_cookies(old, base_psid="old-psid")
            previous = {str(c.name): str(c.value) for c in old.jar if c.name}
            rotated = clone_cookies(old)
            rotated.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
            rotated.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
            rotated.set("SIDCC", "volatile-cc", domain=".google.com", secure=True)
            save_cookies(rotated, base_psid="old-psid", previous=previous)

            cache_file = get_cookies_cache_path(base_psid="old-psid")
            assert cache_file is not None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            assert set(data["rotated_cookies"]) == {"__Secure-1PSID", "__Secure-1PSIDTS"}

            jar = clone_cookies(old)
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock()
            await rotate_1psidts(session, base_psid="old-psid")

            assert extract_cookie_value(jar, "__Secure-1PSID") == "new-psid"
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"
            assert extract_cookie_value(jar, "NID") == "same-nid"
            session.post.assert_not_awaited()

    async def test_expired_cached_rotated_psid_falls_back_to_declared_base_cookies(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "expired-new-psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "expired-new-ts", domain=".google.com", secure=True)
            cache_file = get_cookies_cache_path(base_psid="old-psid")
            assert cache_file is not None
            cache_file.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "__Secure-1PSID",
                                "value": "expired-new-psid",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": time.time() - 60,
                                "updated_at": 200,
                            },
                            {
                                "name": "__Secure-1PSIDTS",
                                "value": "expired-new-ts",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": time.time() - 60,
                                "updated_at": 200,
                            },
                        ],
                        "rotation_interval": 600,
                        "next_rotation_at": time.time() + 500,
                        "rotated_cookies": ["__Secure-1PSID", "__Secure-1PSIDTS"],
                    }
                ),
                encoding="utf-8",
            )
            with patch(
                "gemini_webapi.utils.get_access_token._send_request",
                AsyncMock(return_value=_gemini_init_response()),
            ) as send:
                session = await get_access_token(
                    {"__Secure-1PSID": "old-psid", "__Secure-1PSIDTS": "old-ts"}
                )
                try:
                    sent_jar = send.call_args.args[1]
                    assert extract_cookie_value(sent_jar, "__Secure-1PSID") == "old-psid"
                    assert extract_cookie_value(sent_jar, "__Secure-1PSIDTS") == "old-ts"
                    assert session.base_psid == "old-psid"
                finally:
                    await session.client.close()

    async def test_rejected_cached_rotated_psid_falls_back_to_base_cookies(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "new-psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
            save_cookies(cached, base_psid="old-psid")

            rejected = MagicMock(spec=Response)
            rejected.url = "https://gemini.google.com/app"
            rejected.status_code = 200
            rejected.http_version = 2
            rejected.text = '"SNlM0e":""'
            rejected.raise_for_status = MagicMock()
            accepted = _gemini_init_response()

            async def fake_send_request(
                target: AsyncSession, cookies: Cookies, **kwargs: object
            ) -> MagicMock:
                if extract_cookie_value(cookies, "__Secure-1PSID") == "new-psid":
                    return rejected
                return accepted

            with patch(
                "gemini_webapi.utils.get_access_token._send_request",
                side_effect=fake_send_request,
            ):
                session = await get_access_token(
                    {"__Secure-1PSID": "old-psid", "__Secure-1PSIDTS": "old-ts"}
                )
                try:
                    assert session.cookie_source == "Base cookies"
                    assert session.base_psid == "old-psid"
                    assert session.access_token == "token"
                finally:
                    await session.client.close()


class TestSharedCookieRegistryOutsideLoop(unittest.TestCase):
    def test_cookie_setter_releases_shared_jar_outside_running_loop(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            loop = asyncio.new_event_loop()
            try:

                async def init_client() -> GeminiClient:
                    async def fake_get_access_token(base_cookies, **kwargs):
                        session = _init_session(base_psid="psid")
                        session.client.cookies = clone_cookies(base_cookies)
                        return session

                    client = GeminiClient(cookies="__Secure-1PSID=psid")
                    with (
                        patch(
                            "gemini_webapi.client.get_access_token",
                            AsyncMock(side_effect=fake_get_access_token),
                        ),
                        patch.object(GeminiClient, "_init_rpc", AsyncMock()),
                        patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
                    ):
                        await client.init(auto_refresh=False)
                    return client

                client = loop.run_until_complete(init_client())
                session = client.client
                assert session is not None
                old_shared = session.cookies

                # No running loop here: detaching must not raise RuntimeError.
                client.cookies = {"__Secure-1PSID": "other-psid"}

                assert client._shared_cookie_identity is None
                assert session.cookies is not old_shared
                assert extract_cookie_value(client.cookies, "__Secure-1PSID") == "other-psid"

                async def check_peek():
                    return peek_shared_cookie_jar("psid")

                assert loop.run_until_complete(check_peek()) is None
                loop.run_until_complete(client.close())
            finally:
                loop.close()

    def test_release_shared_jar_uses_identity_not_cache_directory(self):
        loop = asyncio.new_event_loop()
        try:
            with (
                tempfile.TemporaryDirectory() as directory1,
                tempfile.TemporaryDirectory() as directory2,
                patch(
                    "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                    return_value=Path(directory1),
                ),
            ):
                jar = loop.run_until_complete(self._acquire_with_seed("stable-identity", Cookies()))
            with patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory2),
            ):
                release_shared_cookie_jar("stable-identity", jar)
                assert loop.run_until_complete(self._peek("stable-identity")) is None
        finally:
            loop.close()

    def test_shared_jar_is_shared_across_threads_and_event_loops(self):
        barrier = threading.Barrier(2)
        results: dict[str, Cookies] = {}
        errors: list[BaseException] = []

        def worker(name: str) -> None:
            loop = asyncio.new_event_loop()
            try:
                jar = loop.run_until_complete(self._acquire_with_seed("cross-loop", Cookies()))
                results[name] = jar
                barrier.wait(timeout=5)
                jar.set(f"X{name}", "1", domain=".google.com", secure=True)
                barrier.wait(timeout=5)
            except BaseException as exc:
                errors.append(exc)
            finally:
                loop.close()

        threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            assert not errors
            assert results["a"] is results["b"]
            jar = results["a"]
            assert extract_cookie_value(jar, "Xa") == "1"
            assert extract_cookie_value(jar, "Xb") == "1"
            assert peek_shared_cookie_jar("cross-loop") is jar
        finally:
            for _ in range(len(results)):
                release_shared_cookie_jar(
                    "cross-loop", next(iter(results.values())) if results else None
                )
        assert peek_shared_cookie_jar("cross-loop") is None

    @staticmethod
    async def _acquire_with_seed(identity: str, seed: Cookies) -> Cookies:
        return acquire_shared_cookie_jar(identity, seed=seed)

    @staticmethod
    async def _peek(identity: str) -> Cookies | None:
        return peek_shared_cookie_jar(identity)
