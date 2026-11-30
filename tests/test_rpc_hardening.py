"""Offline tests for the November 2026 RPC and cookie hardening.

These cover the protocol changes Google made around 2026-11-19 without touching the network:
the account-status payload, the sign-in redirect, the heartbeat refusal, the init deadlock,
the domain-accurate cookie jar, and the session cookies kept in the cache.
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession, Cookies, Response

from gemini_webapi import GeminiClient
from gemini_webapi.constants import ARTIFACTS_RE, GRPC, AccountStatus
from gemini_webapi.exceptions import APIError
from gemini_webapi.utils.decorators import running
from gemini_webapi.utils.get_access_token import InitSession, _is_gemini_response
from gemini_webapi.utils.rotate_1psidts import extract_cookie_value, save_cookies


def _response(url: str = "https://gemini.google.com/app", text: str = "") -> MagicMock:
    response = MagicMock(spec=Response)
    response.url = url
    response.status_code = 200
    response.text = text
    response.http_version = 2
    return response


def _cookie_jar() -> Cookies:
    jar = Cookies()
    jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
    jar.set("__Secure-1PSIDTS", "psidts", domain=".google.com", secure=True)
    jar.set("OSID", "osid", domain="gemini.google.com", secure=True)
    jar.set("SID", "sid", domain=".google.com", secure=True)
    return jar


def _init_session(language: str = "vi") -> InitSession:
    session = MagicMock(spec=AsyncSession)
    session.cookies = Cookies()
    session.close = AsyncMock()
    return InitSession(
        access_token="token",
        build_label="build",
        session_id="session",
        language=language,
        push_id="push",
        client=session,
        cookie_source="Base Cookies",
    )


class TestProtocolHardening(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_user_status_sends_payload_one(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with patch.object(
            GeminiClient, "_batch_execute", AsyncMock(return_value=_response())
        ) as batch:
            await client._fetch_user_status()

        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.GET_USER_STATUS
        assert payloads[0].payload == "[1]"

    async def test_sync_activity_reads_the_heartbeat_refusal(self):
        client = GeminiClient()
        assert client.account_status == AccountStatus.AVAILABLE
        # [null, "otAQ7b", null, null, null, [7]] is a refused RPC: permission denied.
        refusal = json.dumps([[None, GRPC.READ_USER_PREFERENCES, None, None, None, [7]]])
        with patch.object(
            GeminiClient, "_batch_execute", AsyncMock(return_value=_response(text=refusal))
        ):
            await client._sync_activity()

        assert client.account_status == AccountStatus.UNAUTHENTICATED


class TestSignInGuard(unittest.TestCase):
    def test_a_gemini_response_is_accepted(self):
        assert _is_gemini_response(_response("https://gemini.google.com/app"))

    def test_a_sign_in_redirect_is_rejected(self):
        redirect = "https://accounts.google.com/v3/signin/identifier?flowName=GlifWebSignIn"
        assert not _is_gemini_response(_response(redirect))


class TestCookieJar(unittest.TestCase):
    def test_a_complete_jar_is_kept_with_its_domains(self):
        client = GeminiClient(cookies=_cookie_jar())

        assert client._base_psid == "psid"
        assert extract_cookie_value(client._cookies, "OSID") == "osid"
        osid = next(cookie for cookie in client._cookies.jar if cookie.name == "OSID")
        assert osid.domain == "gemini.google.com"

    def test_a_cookie_header_builds_a_domain_aware_jar(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid; OSID=osid; COMPASS=compass; SID=sid")

        assert client._base_psid == "psid"
        domains = {cookie.name: cookie.domain for cookie in client._cookies.jar}
        assert domains["OSID"] == "gemini.google.com"
        assert domains["COMPASS"] == ".gemini.google.com"
        assert domains["SID"] == ".google.com"

    def test_a_mapping_builds_a_domain_aware_jar(self):
        client = GeminiClient(cookies={"__Secure-1PSID": "psid", "OSID": "osid"})

        assert client._base_psid == "psid"
        osid = next(cookie for cookie in client._cookies.jar if cookie.name == "OSID")
        assert osid.domain == "gemini.google.com"

    def test_session_cookies_are_kept_in_the_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            save_cookies(_cookie_jar(), base_psid="psid")
            cache_files = list(Path(directory).glob("*.json"))
            assert len(cache_files) == 1
            data = json.loads(cache_files[0].read_text(encoding="utf-8"))

        names = {cookie["name"] for cookie in data["cookies"]}
        assert "OSID" in names
        assert "SID" in names


class TestInitLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_a_failed_init_clears_state_without_writing_the_cache(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session()),
            ),
            patch.object(
                GeminiClient,
                "_init_rpc",
                AsyncMock(side_effect=APIError("Batch execution failed", status_code=400)),
            ),
            patch("gemini_webapi.client.save_cookies") as save,
        ):
            raised: APIError | None = None
            try:
                await asyncio.wait_for(client.init(auto_refresh=False), timeout=2)
            except APIError as exc:
                raised = exc

        assert raised is not None
        assert client._running is False
        assert client._initializing is False
        save.assert_not_called()

    async def test_the_language_can_be_overridden(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session(language="vi")),
            ),
            patch.object(GeminiClient, "_init_rpc", AsyncMock()),
        ):
            await client.init(auto_refresh=False, language="en")

        assert client.language == "en"
        await client.close()

    async def test_the_running_retry_does_not_re_enter_init(self):
        class FakeClient:
            _initializing = True
            _running = True
            calls = 0

            async def close(self):
                return None

        @running(retry=3)
        async def refused(client):
            client.calls += 1
            raise APIError("refused", status_code=400)

        fake = FakeClient()
        raised: APIError | None = None
        try:
            await asyncio.wait_for(refused(fake), timeout=2)
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert fake.calls == 1


class TestArtifacts(unittest.TestCase):
    def test_the_whole_artifact_suffix_is_removed(self):
        text = "before http://googleusercontent.com/image_generation_content/0_974 after"

        assert ARTIFACTS_RE.sub("", text) == "before  after"
