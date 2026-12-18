"""Offline tests for the RPC, init, and cookie hardening."""

import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession, Cookies, Response
from curl_cffi.requests.exceptions import HTTPError

from gemini_webapi import GeminiClient
from gemini_webapi.constants import (
    ARTIFACTS_RE,
    BROWSER_COOKIE_CACHE_KEY,
    GRPC,
    AccountStatus,
    Endpoint,
)
from gemini_webapi.exceptions import APIError, AuthError
from gemini_webapi.types import AvailableModel, ChatInfo, RPCData
from gemini_webapi.utils.botguard import (
    BotGuardProvider,
    _normalize_node_path,
    impersonated_user_agent,
)
from gemini_webapi.utils.decorators import running
from gemini_webapi.utils.get_access_token import (
    InitSession,
    _extract_payload,
    _is_gemini_response,
    _jar_from_browser_cookies,
    _load_cached_jar,
    get_access_token,
)
from gemini_webapi.utils.rotate_1psidts import (
    RotationSettings,
    extract_cookie_value,
    get_cookies_cache_path,
    rotate_1psidts,
    save_cookies,
)
from gemini_webapi.utils.upload_file import (
    _sanitize_filename,
    _sniff_extension,
    upload_file,
)


def _response(url: str = "https://gemini.google.com/app", text: str = "") -> MagicMock:
    response = MagicMock(spec=Response)
    response.url = url
    response.status_code = 200
    response.text = text
    response.http_version = 2
    return response


def _rotation_page(
    token: str = "token", interval: str = "600.0", og_pid: str = "658.0"
) -> MagicMock:
    response = MagicMock(spec=Response)
    response.status_code = 200
    response.http_version = 2
    response.text = f"<script>init('{token}',  {og_pid} ,  0.0 ,  0.0 ,  {interval} )</script>"
    response.raise_for_status = MagicMock()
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
        cookie_source="Base Cookies",
        base_psid="psid",
        cache_key=None,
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

    async def test_fetch_user_status_reads_personal_context_setting(self):
        def response_text(disabled: bool | None) -> str:
            payload: list[Any] = [None] * 25
            payload[14] = 1000
            payload[15] = []
            if disabled is not None:
                payload[21] = [
                    "Personal Intelligence",
                    "Personalize chat if helpful",
                    "Don't personalize this chat",
                    "https://example.com/icon.svg",
                    not disabled,
                    True,
                ]
            return json.dumps([[None, GRPC.GET_USER_STATUS, json.dumps(payload)]])

        for disabled, expected in ((False, False), (True, True), (None, None)):
            client = GeminiClient()
            with patch.object(
                GeminiClient,
                "_batch_execute",
                AsyncMock(return_value=_response(text=response_text(disabled))),
            ):
                await client._fetch_user_status()
            assert client._personal_context_disabled is expected

            client.client = MagicMock(spec=AsyncSession)
            session = client._ensure_process_session()
            assert session.personal_context_disabled is expected

    async def test_fetch_preferences_reads_memory_and_auto_model_selection_settings(self):
        for memory_enabled, auto_selection_enabled in (
            (True, True),
            (False, False),
            (True, False),
        ):
            preferences: list[Any] = [None] * 196
            preferences[24] = memory_enabled
            preferences[-1] = {"261": auto_selection_enabled}
            response = _response(
                text=json.dumps(
                    [
                        [
                            None,
                            GRPC.READ_USER_PREFERENCES,
                            json.dumps([preferences]),
                        ]
                    ]
                )
            )
            client = GeminiClient()
            with patch.object(
                GeminiClient,
                "_batch_execute",
                AsyncMock(return_value=response),
            ):
                await client._fetch_preferences()

            assert client._memory_options_enabled is memory_enabled
            assert client._auto_model_selection_enabled is auto_selection_enabled

            client.client = MagicMock(spec=AsyncSession)
            session = client._ensure_process_session()
            assert session.memory_options_enabled is memory_enabled
            assert session.auto_model_selection_enabled is auto_selection_enabled

    async def test_fetch_preferences_payload_includes_field_324(self):
        client = GeminiClient()
        with patch.object(
            GeminiClient,
            "_batch_execute",
            AsyncMock(return_value=_response(text="")),
        ) as batch:
            await client._fetch_preferences()

        payload = json.loads(batch.call_args.args[0][0].payload)
        assert payload[1][-2:] == [324, 348]
        assert len(payload[1]) == 200

    async def test_sync_activity_throttles_repeated_calls_for_ten_seconds(self):
        client = GeminiClient()
        batch = AsyncMock(return_value=_response(text=""))
        with patch.object(GeminiClient, "_batch_execute", batch):
            with patch("gemini_webapi.client.time.time", return_value=1000.0):
                await client._sync_activity()
            with patch("gemini_webapi.client.time.time", return_value=1009.0):
                await client._sync_activity()
            assert batch.await_count == 1
            with patch("gemini_webapi.client.time.time", return_value=1010.0):
                await client._sync_activity()
            assert batch.await_count == 2

    async def test_activity_watchdog_uses_five_minute_interval(self):
        client = GeminiClient()
        client._running = True
        client.last_activity_time = 1000.0
        now = [1000.0]
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)
            now[0] += delay

        def stop() -> None:
            client._running = False

        sync = AsyncMock(side_effect=stop)
        with (
            patch("gemini_webapi.client.time.time", side_effect=lambda: now[0]),
            patch("gemini_webapi.client.asyncio.sleep", fake_sleep),
            patch.object(GeminiClient, "_sync_activity", sync),
        ):
            await client.start_activity_watchdog()

        assert sum(sleeps) == 300.0
        sync.assert_awaited_once()
        assert client._running is False

    async def test_recent_chats_and_read_chat_use_live_payloads(self):
        client = GeminiClient()
        recent_response = _response(
            text=json.dumps([[None, GRPC.LIST_CONVERSATIONS, "[null,null,[]]"]])
        )
        with patch.object(
            GeminiClient,
            "_batch_execute",
            AsyncMock(return_value=recent_response),
        ) as batch:
            await client._fetch_recent_chats()

        recent_payload = json.loads(batch.call_args.args[0][0].payload)
        assert recent_payload == [26, None, [None, None, 1, None, None, None, None, None, None, 1]]

        read_response = _response(text=json.dumps([[None, GRPC.LIST_CONVERSATION_TURNS, "[]"]]))
        with patch.object(
            GeminiClient,
            "_batch_execute",
            AsyncMock(return_value=read_response),
        ) as batch:
            await client.read_chat("c_abc")

        read_payload = json.loads(batch.call_args.args[0][0].payload)
        assert read_payload == ["c_abc", 10, None, 1, [0], [4, 52, 12], None, 1]

    async def test_read_chat_restores_deep_research_plan(self):
        plan_payload = [
            "Research title",
            [["1", "Step one", "Do something"]],
            "5 minutes",
            ["Start research"],
            ["https://example.com/confirm"],
            ["Modify plan"],
        ]
        rich = [None] * 7 + [[], {"56": plan_payload}]
        candidate = [
            "rc_plan",
            ["Plan response"],
            None,
            None,
            None,
            None,
            None,
            None,
            [2],
            "en",
            None,
            None,
            rich,
        ]
        turn = [
            ["c_plan", "r_plan"],
            None,
            [
                ["Make a research plan", None, None, None, [[]]],
                2,
                None,
                1,
                "8c46e95b1a07cecc",
                None,
                None,
                None,
                False,
                None,
                [],
            ],
            [[candidate]],
        ]
        response = _response(
            text=json.dumps(
                [["wrb.fr", GRPC.LIST_CONVERSATION_TURNS, json.dumps([[turn], None, None])]]
            )
        )
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
            history = await client.read_chat("c_plan")

        assert history is not None
        model_output = history.turns[0].model_output
        assert model_output is not None
        plan = model_output.candidates[0].deep_research_plan
        assert plan is not None
        assert plan.title == "Research title"
        assert plan.steps == ["Step one: Do something"]
        assert plan.eta_text == "5 minutes"
        assert plan.confirm_prompt == "Start research"
        assert plan.confirmation_url == "https://example.com/confirm"
        assert plan.modify_prompt == "Modify plan"
        assert plan.metadata == ["c_plan", "r_plan"]
        assert plan.cid == "c_plan"

    async def test_read_chat_returns_none_while_candidate_is_still_generating(self):
        candidate = [
            "rc_wait",
            [""],
            None,
            None,
            None,
            None,
            None,
            None,
            [1],
            "en",
            None,
            None,
            [None] * 7 + [[]],
        ]
        turn = [
            ["c_wait", "r_wait"],
            None,
            [
                ["Create a plan", None, None, None, [[]]],
                2,
                None,
                1,
                "8c46e95b1a07cecc",
                None,
                None,
                None,
                False,
                None,
                [],
            ],
            [[candidate]],
        ]
        response = _response(
            text=json.dumps(
                [["wrb.fr", GRPC.LIST_CONVERSATION_TURNS, json.dumps([[turn], None, None])]]
            )
        )
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
            history = await client.read_chat("c_wait")

        assert history is None

    async def test_read_chat_raises_server_error(self):
        response = _response(
            text=json.dumps(
                [
                    [
                        "wrb.fr",
                        GRPC.LIST_CONVERSATION_TURNS,
                        None,
                        None,
                        None,
                        [
                            5,
                            None,
                            [
                                [
                                    "type.googleapis.com/assistant.boq.bard.application.BardErrorInfo",
                                    [1167, None, "Unable to load conversation. (1167)"],
                                ]
                            ],
                        ],
                        "generic",
                    ]
                ]
            )
        )
        client = GeminiClient()
        error: APIError | None = None
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
            try:
                await client.read_chat("c_missing")
            except APIError as e:
                error = e
        assert error is not None
        assert "Unable to load conversation. (1167)" in str(error)

    async def test_read_chat_propagates_transport_errors(self):
        client = GeminiClient()
        error: APIError | None = None
        with patch.object(
            GeminiClient,
            "_batch_execute",
            AsyncMock(side_effect=APIError("network down")),
        ):
            try:
                await client.read_chat("c_error")
            except APIError as e:
                error = e
        assert error is not None
        assert "network down" in str(error)

    async def test_read_chat_reject_code_marks_unauthenticated(self):
        client = GeminiClient()
        response = _response(
            text=json.dumps([[None, GRPC.LIST_CONVERSATION_TURNS, None, None, None, [7]]])
        )
        error: APIError | None = None
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
            try:
                await client.read_chat("c_denied")
            except APIError as e:
                error = e
        assert error is not None
        assert "Permission denied" in str(error)
        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_delete_chat_checks_rpc_and_updates_cached_list(self):
        client = GeminiClient()
        client._recent_chats = [
            ChatInfo(cid="c_keep", title="Keep", timestamp=1.0),
            ChatInfo(cid="c_drop", title="Drop", timestamp=2.0),
        ]
        delete_response = _response(text=json.dumps([["wrb.fr", GRPC.DELETE_CONVERSATION, "[]"]]))
        tasks_response = _response(
            text=json.dumps([["wrb.fr", GRPC.GET_TASKS_IN_CONVERSATION, "[]"]])
        )
        batch = AsyncMock(side_effect=[delete_response, tasks_response])
        with patch.object(GeminiClient, "_batch_execute", batch):
            await client.delete_chat("c_drop")

        assert [chat.cid for chat in client.list_chats() or []] == ["c_keep"]
        calls = batch.await_args_list
        assert json.loads(calls[0].args[0][0].payload) == ["c_drop"]
        assert json.loads(calls[1].args[0][0].payload) == ["c_drop", [1, None, 0, 1]]

    async def test_delete_chat_raises_when_rpc_rejected(self):
        client = GeminiClient()
        client._recent_chats = [ChatInfo(cid="c_keep", title="Keep", timestamp=1.0)]
        response = _response(
            text=json.dumps([[None, GRPC.DELETE_CONVERSATION, None, None, None, [7]]])
        )
        batch = AsyncMock(return_value=response)
        with patch.object(GeminiClient, "_batch_execute", batch):
            try:
                await client.delete_chat("c_keep")
            except APIError:
                pass
            else:
                self.fail("delete_chat did not raise APIError")

        assert [chat.cid for chat in client.list_chats() or []] == ["c_keep"]
        assert batch.await_count == 1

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

    async def test_generate_content_auth_error_marks_unauthenticated(self):
        client = GeminiClient()
        client._running = True
        client._model_registry["gemini-pro"] = AvailableModel(
            model_id="model-1",
            model_name="gemini-pro",
            display_name="Gemini Pro",
            description="",
            capacity=1,
            model_number=3,
        )

        async def refused(*args, **kwargs):
            for _ in ():
                yield
            raise AuthError("processSession authentication failed: denied")

        sync = AsyncMock()
        with (
            patch.object(GeminiClient, "_sync_activity", sync),
            patch.object(GeminiClient, "_generate_process_session", refused),
        ):
            try:
                await client.generate_content("hi")
            except AuthError:
                pass
            else:
                self.fail("generate_content did not raise AuthError")

        sync.assert_not_awaited()
        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_generate_content_stream_auth_error_marks_unauthenticated(self):
        client = GeminiClient()
        client._running = True
        client._model_registry["gemini-pro"] = AvailableModel(
            model_id="model-1",
            model_name="gemini-pro",
            display_name="Gemini Pro",
            description="",
            capacity=1,
            model_number=3,
        )

        async def refused(*args, **kwargs):
            for _ in ():
                yield
            raise AuthError("processSession authentication failed: denied")

        sync = AsyncMock()
        with (
            patch.object(GeminiClient, "_sync_activity", sync),
            patch.object(GeminiClient, "_generate_process_session", refused),
        ):
            try:
                async for _chunk in client.generate_content_stream("hi"):
                    pass
            except AuthError:
                pass
            else:
                self.fail("generate_content_stream did not raise AuthError")

        sync.assert_not_awaited()
        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_auto_refresh_auth_error_marks_unauthenticated(self):
        client = GeminiClient()
        client._running = True
        client.client = MagicMock(spec=AsyncSession)
        with (
            patch("gemini_webapi.client.asyncio.sleep", AsyncMock()),
            patch(
                "gemini_webapi.client.rotate_1psidts",
                AsyncMock(side_effect=AuthError("rejected")),
            ),
        ):
            await client.start_auto_refresh()

        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_auto_refresh_starts_immediately_and_uses_server_interval(self):
        client = GeminiClient()
        client._running = True
        client.client = MagicMock(spec=AsyncSession)
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        rotate = AsyncMock(side_effect=[("new-ts", 120.0), AuthError("rejected")])
        with (
            patch("gemini_webapi.client.asyncio.sleep", side_effect=fake_sleep),
            patch("gemini_webapi.client.random.uniform", return_value=0.25),
            patch("gemini_webapi.client.rotate_1psidts", rotate),
        ):
            await client.start_auto_refresh()

        assert sleeps == [0.0, 120.25, 120.25]
        assert rotate.await_count == 2
        assert rotate.await_args_list[0].kwargs["defer_if_unscheduled"] is True

    async def test_auto_refresh_doubles_interval_on_failure(self):
        client = GeminiClient()
        client._running = True
        client.client = MagicMock(spec=AsyncSession)
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        rotate = AsyncMock(
            side_effect=[RuntimeError("boom"), ("new-ts", 600.0), AuthError("rejected")]
        )
        with (
            patch("gemini_webapi.client.asyncio.sleep", side_effect=fake_sleep),
            patch("gemini_webapi.client.random.uniform", return_value=0.0),
            patch("gemini_webapi.client.rotate_1psidts", rotate),
        ):
            await client.start_auto_refresh()

        assert sleeps == [0.0, 1200.0, 600.0, 600.0]

    async def test_batch_execute_auth_status_marks_unauthenticated(self):
        for status_code in (401,):
            client = GeminiClient()
            client._running = True
            response = _response()
            response.status_code = status_code
            session = MagicMock(spec=AsyncSession)
            session.post = AsyncMock(return_value=response)
            client.client = session
            raised: AuthError | None = None
            with patch.object(GeminiClient, "close", AsyncMock()) as close:
                try:
                    await client._batch_execute(
                        [RPCData(rpcid=GRPC.GET_USER_STATUS, payload="[1]")]
                    )
                except AuthError as exc:
                    raised = exc

            assert raised is not None
            assert str(status_code) in str(raised)
            assert client.account_status == AccountStatus.UNAUTHENTICATED
            close.assert_awaited_once()

    async def test_batch_execute_uses_initial_headers_before_model_loaded(self):
        client = GeminiClient()
        client._running = True
        response = _response()
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)
        client.client = session

        await client._batch_execute([RPCData(rpcid=GRPC.GET_USER_STATUS, payload="[1]")])

        assert session.post.await_args is not None
        headers = session.post.await_args.kwargs["headers"]
        assert headers["x-goog-ext-73010989-jspb"] == "[]"
        header = json.loads(headers["x-goog-ext-525001261-jspb"])
        assert header[14] is None
        assert header[15] is None
        assert header[24] is None
        assert header[28] == [1]

    async def test_batch_execute_forbidden_status_is_not_auth_error(self):
        client = GeminiClient()
        client._running = True
        response = _response()
        response.status_code = 403
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)
        client.client = session
        raised: APIError | None = None
        with patch.object(GeminiClient, "close", AsyncMock()):
            try:
                await client._batch_execute([RPCData(rpcid=GRPC.GET_USER_STATUS, payload="[1]")])
            except APIError as exc:
                raised = exc

        assert raised is not None
        assert raised.status_code == 403
        assert client.account_status == AccountStatus.AVAILABLE

    async def test_batch_execute_non_auth_status_remains_api_error(self):
        client = GeminiClient()
        client._running = True
        response = _response()
        response.status_code = 400
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)
        client.client = session
        raised: APIError | None = None
        with patch.object(GeminiClient, "close", AsyncMock()):
            try:
                await client._batch_execute([RPCData(rpcid=GRPC.GET_USER_STATUS, payload="[1]")])
            except APIError as exc:
                raised = exc

        assert raised is not None
        assert raised.status_code == 400
        assert client.account_status == AccountStatus.AVAILABLE

    async def test_upload_auth_error_marks_generate_content_unauthenticated(self):
        client = GeminiClient()
        client.client = MagicMock(spec=AsyncSession)
        sync = AsyncMock()
        with (
            patch.object(GeminiClient, "_sync_activity", sync),
            patch(
                "gemini_webapi.client.upload_file",
                AsyncMock(side_effect=AuthError("upload denied")),
            ),
        ):
            try:
                await client.generate_content("hi", files=[b"data"])
            except AuthError:
                pass
            else:
                self.fail("generate_content did not raise AuthError")

        sync.assert_not_awaited()
        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_upload_auth_error_passes_client_pctx_to_upload_file(self):
        for stream in (False, True):
            client = GeminiClient()
            client.client = MagicMock(spec=AsyncSession)
            client.client_pctx = "CgcSBWjK7pYx"
            client.upload_base_url = "https://push.clients6.google.com/upload/"
            upload = AsyncMock(side_effect=AuthError("upload denied"))
            raised: AuthError | None = None
            with patch("gemini_webapi.client.upload_file", upload):
                try:
                    if stream:
                        async for _chunk in client.generate_content_stream("hi", files=[b"data"]):
                            pass
                    else:
                        await client.generate_content("hi", files=[b"data"])
                except AuthError as exc:
                    raised = exc

            assert raised is not None
            assert upload.await_args is not None
            assert upload.await_args.kwargs["client_pctx"] == "CgcSBWjK7pYx"
            assert (
                upload.await_args.kwargs["upload_base_url"]
                == "https://push.clients6.google.com/upload/"
            )

    async def test_upload_auth_error_marks_generate_content_stream_unauthenticated(self):
        client = GeminiClient()
        client.client = MagicMock(spec=AsyncSession)
        sync = AsyncMock()
        with (
            patch.object(GeminiClient, "_sync_activity", sync),
            patch(
                "gemini_webapi.client.upload_file",
                AsyncMock(side_effect=AuthError("upload denied")),
            ),
        ):
            try:
                async for _chunk in client.generate_content_stream("hi", files=[b"data"]):
                    pass
            except AuthError:
                pass
            else:
                self.fail("generate_content_stream did not raise AuthError")

        sync.assert_not_awaited()
        assert client.account_status == AccountStatus.UNAUTHENTICATED


class TestSignInGuard(unittest.TestCase):
    def test_init_payload_extracts_escaped_skill_push_id_and_pctx(self):
        config0: list[Any] = [None] * 24
        config0[0] = [0, "www.gstatic.com", "og.qtm", "com.vn", "vi", "321", 0]
        config0[23] = [
            [None, None, None, "https://accounts.google.com/RotateCookiesPage"],
            4,
            None,
            None,
            None,
            7,
            0,
        ]
        text = (
            '"SNlM0e":"token" '
            r"\"Ylro7b\":\"CgcSBWjK7pYx\" "
            r"\"45785737\":\"feeds/or3baakvdgsg4i\" "
            '"W3Yyqf":"100993285818414993121" '
            '"h1eoVe":"https://push.clients6.google.com/upload/" '
            '"GK6dn":"https://geminiweb-pa.clients6.google.com" '
            f"gbar_={{CONFIG:{json.dumps([config0])}}}"
        )
        payload = _extract_payload(_response(text=text))
        assert payload is not None
        assert payload.client_pctx == "CgcSBWjK7pYx"
        assert payload.skill_push_id == "feeds/or3baakvdgsg4i"
        assert payload.obfuscated_gaia_id == "100993285818414993121"
        assert payload.process_session_base_url == "https://geminiweb-pa.clients6.google.com"
        assert payload.upload_base_url == "https://push.clients6.google.com/upload/"
        assert payload.rotation_settings == RotationSettings(
            page_url="https://accounts.google.com/RotateCookiesPage",
            og_pid=321,
            rot=4,
            exp_id=7,
        )

    def test_init_payload_uses_skill_push_fallback_when_flag_disabled(self):
        text = (
            '"SNlM0e":"token" '
            r"\"45785736\":false "
            r"\"45785737\":\"feeds/or3baakvdgsg4i\" "
            r"\"KnDnFf\":\"feeds/nrij2vo2gajxiu\""
        )
        payload = _extract_payload(_response(text=text))
        assert payload is not None
        assert payload.skill_push_id == "feeds/nrij2vo2gajxiu"

    def test_init_payload_decodes_escaped_process_session_base_url(self):
        text = r'"SNlM0e":"token" \"GK6dn\":\"https:\/\/geminiweb-pa.clients6.google.com\"'
        payload = _extract_payload(_response(text=text))
        assert payload is not None
        assert payload.process_session_base_url == "https://geminiweb-pa.clients6.google.com"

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

    def test_replacing_cookies_resets_identity_domains_and_removes_old_entries(self):
        client = GeminiClient(cookies="__Secure-1PSID=old; OSID=old-osid")
        client._cache_key = BROWSER_COOKIE_CACHE_KEY
        client.cookies = {"__Secure-1PSID": "new", "OSID": "osid"}

        assert client._base_psid == "new"
        assert client._cache_key is None
        assert extract_cookie_value(client._cookies, "__Secure-1PSID") == "new"
        assert extract_cookie_value(client._cookies, "OSID") == "osid"
        osid = next(cookie for cookie in client._cookies.jar if cookie.name == "OSID")
        assert osid.domain == "gemini.google.com"
        assert len(client._cookies.jar) == 2

    def test_browser_cookie_jar_preserves_full_session_cookies(self):
        jar = _jar_from_browser_cookies(
            [
                {
                    "name": "__Secure-1PSID",
                    "value": "psid",
                    "domain": ".google.com",
                    "path": "/",
                },
                {
                    "name": "__Secure-1PSIDTS",
                    "value": "psidts",
                    "domain": ".google.com",
                    "path": "/",
                },
                {
                    "name": "SAPISID",
                    "value": "sapisid",
                    "domain": ".google.com",
                    "path": "/",
                },
                {
                    "name": "__Secure-1PAPISID",
                    "value": "one-papisid",
                    "domain": ".google.com",
                    "path": "/",
                },
                {
                    "name": "OSID",
                    "value": "osid",
                    "domain": "gemini.google.com",
                    "path": "/",
                },
            ]
        )

        assert extract_cookie_value(jar, "SAPISID") == "sapisid"
        assert extract_cookie_value(jar, "__Secure-1PAPISID") == "one-papisid"
        assert extract_cookie_value(jar, "OSID") == "osid"
        osid = next(cookie for cookie in jar.jar if cookie.name == "OSID")
        assert osid.domain == "gemini.google.com"

    def test_session_cookies_are_kept_in_the_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cache_file = get_cookies_cache_path(base_psid="base-psid")
            assert cache_file is not None
            assert cache_file != get_cookies_cache_path(base_psid="other-psid")
            save_cookies(_cookie_jar(), base_psid="base-psid")
            cache_files = list(Path(directory).glob("*.json"))
            assert cache_files == [cache_file]
            assert cache_file.name.startswith(".cached_cookies_")
            data = json.loads(cache_file.read_text(encoding="utf-8"))

            rotated = Cookies()
            rotated.set("__Secure-1PSID", "rotated", domain=".google.com", secure=True)
            rotated.set("__Secure-1PSIDTS", "new-psidts", domain=".google.com", secure=True)
            save_cookies(rotated, base_psid="base-psid")
            assert get_cookies_cache_path(base_psid="base-psid") == cache_file
            assert list(Path(directory).glob("*.json")) == [cache_file]
            rotated_data = json.loads(cache_file.read_text(encoding="utf-8"))

        assert "alias" not in data
        names = {cookie["name"] for cookie in data["cookies"]}
        assert "OSID" in names
        assert "SID" in names
        rotated_values = {cookie["name"]: cookie["value"] for cookie in rotated_data["cookies"]}
        assert rotated_values["__Secure-1PSID"] == "rotated"
        assert rotated_values["__Secure-1PSIDTS"] == "new-psidts"

    def test_stale_client_save_does_not_overwrite_newer_cached_cookie(self):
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

            stale = Cookies()
            stale.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            stale.set("__Secure-1PSIDTS", "old-ts", domain=".google.com", secure=True)
            save_cookies(
                stale,
                base_psid="psid",
                previous={"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "old-ts"},
            )
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            values = {cookie["name"]: cookie["value"] for cookie in saved["cookies"]}
            assert values["__Secure-1PSIDTS"] == "fresh-ts"

    def test_corrupted_cookie_cache_entries_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_file = Path(directory) / "cache.json"
            cache_file.write_text(
                json.dumps(
                    {
                        "cookies": [
                            "not-a-dict",
                            {"name": "x", "value": "y", "expires": "bad"},
                            {
                                "name": "__Secure-1PSID",
                                "value": "psid",
                                "domain": ".google.com",
                            },
                            {
                                "name": "other",
                                "value": "secret",
                                "domain": "example.com",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            jar = _load_cached_jar(cache_file)
            assert jar is not None
            assert extract_cookie_value(jar, "__Secure-1PSID") == "psid"
            assert extract_cookie_value(jar, "x") == "y"
            assert extract_cookie_value(jar, "other") is None


class TestCookieCacheRotation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        random_patch = patch("gemini_webapi.utils.rotate_1psidts.random.uniform", return_value=0.0)
        random_patch.start()
        self.addCleanup(random_patch.stop)

    async def test_unscheduled_rotation_is_deferred_for_client(self):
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
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock()
            started_at = time.time()
            cookie, interval = await rotate_1psidts(
                session, base_psid="psid", defer_if_unscheduled=True
            )
            assert cookie == "old-ts"
            assert interval == 600.0
            session.get.assert_awaited_once()
            session.post.assert_not_awaited()
            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert saved["rotation_interval"] == 600.0
            assert started_at + 590 <= saved["next_rotation_at"] <= time.time() + 600

    async def test_fresh_cache_rotation_skips_post_and_refreshes_jar(self):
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
            response = MagicMock(spec=Response)
            response.status_code = 200
            response.http_version = 2
            response.text = ""
            response.raise_for_status = MagicMock()

            async def fake_post(**kwargs):
                jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                return response

            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(side_effect=fake_post)

            new_ts, interval = await rotate_1psidts(session, base_psid="psid")
            assert new_ts == "new-ts"
            assert interval is None
            jar.set("__Secure-1PSIDTS", "stale-ts", domain=".google.com", secure=True)
            new_ts, remaining = await rotate_1psidts(session, base_psid="psid")
            assert new_ts == "new-ts"
            assert remaining is not None
            assert 0 < remaining <= 600
            session.get.assert_awaited_once()
            assert session.post.await_count == 1
            assert extract_cookie_value(jar, "__Secure-1PSIDTS") == "new-ts"

    async def test_rotation_schedule_survives_restart_and_cookie_save(self):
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
            started_at = time.time()
            await rotate_1psidts(session, base_psid="psid")

            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert saved["rotation_interval"] == 600.0
            assert started_at + 590 <= saved["next_rotation_at"] <= time.time() + 600

            save_cookies(jar, base_psid="psid")
            preserved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert preserved["rotation_interval"] == 600.0
            assert preserved["next_rotation_at"] == saved["next_rotation_at"]

            restarted_jar = Cookies()
            restarted_jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            restarted = MagicMock(spec=AsyncSession)
            restarted.cookies = restarted_jar
            restarted.get = AsyncMock(return_value=_rotation_page())
            restarted.post = AsyncMock()
            with patch(
                "gemini_webapi.utils.rotate_1psidts.time.time", return_value=started_at + 120
            ):
                cookie, remaining = await rotate_1psidts(restarted, base_psid="psid")
            assert cookie == "new-ts"
            assert remaining is not None
            assert 400 <= remaining <= 490
            restarted.get.assert_awaited_once()
            restarted.post.assert_not_awaited()

    async def test_failed_rotation_persists_backoff_for_restarts(self):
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
            response = MagicMock(spec=Response)
            response.status_code = 429
            response.http_version = 2
            response.raise_for_status = MagicMock(side_effect=HTTPError("429 Too Many Requests"))
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(return_value=response)
            started_at = time.time()
            raised: HTTPError | None = None
            try:
                await rotate_1psidts(session, base_psid="psid")
            except HTTPError as exc:
                raised = exc
            assert raised is not None

            cache_file = get_cookies_cache_path(base_psid="psid")
            assert cache_file is not None
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            assert saved["rotation_interval"] == 1200.0
            assert started_at + 1190 <= saved["next_rotation_at"] <= time.time() + 1200

            restarted_jar = Cookies()
            restarted_jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            restarted = MagicMock(spec=AsyncSession)
            restarted.cookies = restarted_jar
            restarted.get = AsyncMock(return_value=_rotation_page())
            restarted.post = AsyncMock()
            with patch(
                "gemini_webapi.utils.rotate_1psidts.time.time", return_value=started_at + 120
            ):
                cookie, remaining = await rotate_1psidts(restarted, base_psid="psid")
            assert cookie == "old-ts"
            assert remaining is not None
            assert 1080 <= remaining <= 1190
            restarted.get.assert_awaited_once()
            restarted.post.assert_not_awaited()

    async def test_rotation_returns_server_interval(self):
        async def check_interval(body: str, expected: float | None) -> None:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch(
                    "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                    return_value=Path(directory),
                ),
            ):
                jar = Cookies()
                jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
                response = MagicMock(spec=Response)
                response.status_code = 200
                response.http_version = 2
                response.text = body
                response.raise_for_status = MagicMock()

                async def fake_post(**kwargs):
                    jar.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
                    return response

                session = MagicMock(spec=AsyncSession)
                session.cookies = jar
                session.get = AsyncMock(return_value=_rotation_page())
                session.post = AsyncMock(side_effect=fake_post)

                new_ts, interval = await rotate_1psidts(session, base_psid="psid")
                assert new_ts == "new-ts"
                assert interval == expected

        await check_interval(')]}\'\n\n[["identity.hfcr",600],["di",8]]', 600.0)
        await check_interval(')]}\'\n\n[["identity.hfcr",30],["di",8]]', 60.0)
        await check_interval("not-json", None)

    async def test_rotation_matches_live_page_params_headers_and_body(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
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
            session.get = AsyncMock(
                return_value=_rotation_page(token="-574451001510823089", og_pid="321.0")
            )
            session.post = AsyncMock(side_effect=fake_post)
            settings = RotationSettings(
                page_url="https://accounts.google.com/RotateCookiesPage",
                og_pid=321,
                rot=4,
                exp_id=7,
            )

            with (
                patch(
                    "gemini_webapi.utils.rotate_1psidts.random.uniform",
                    return_value=0.5,
                ),
                patch(
                    "gemini_webapi.utils.rotate_1psidts.asyncio.sleep",
                    new_callable=AsyncMock,
                ) as sleep,
            ):
                await rotate_1psidts(session, base_psid="psid", rotation_settings=settings)
            sleep.assert_awaited_once_with(0.5)

            assert session.get.await_args is not None
            get_args = session.get.await_args
            assert get_args.args[0] == settings.page_url
            assert get_args.kwargs["params"] == {
                "og_pid": "321",
                "rot": "4",
                "origin": "https://gemini.google.com",
                "exp_id": "7",
            }
            page_url = (
                "https://accounts.google.com/RotateCookiesPage?"
                "og_pid=321&rot=4&origin=https%3A%2F%2Fgemini.google.com&exp_id=7"
            )
            assert get_args.kwargs["headers"]["Referer"] == "https://gemini.google.com/"

            assert session.post.await_args is not None
            post_args = session.post.await_args
            assert post_args.kwargs["url"] == Endpoint.ROTATE_COOKIES
            assert post_args.kwargs["data"] == '[321,"-574451001510823089"]'
            headers = post_args.kwargs["headers"]
            assert headers["Referer"] == page_url
            assert headers["Origin"] == "https://accounts.google.com"
            assert headers["Content-Type"] == "application/json"
            assert headers["Accept"] == "*/*"
            assert headers["Cache-Control"] == "no-cache"
            assert headers["Pragma"] == "no-cache"
            assert headers["Sec-Fetch-Dest"] == "empty"
            assert headers["Sec-Fetch-Mode"] == "same-origin"
            assert headers["Sec-Fetch-Site"] == "same-origin"

    async def test_auth_status_from_rotation_raises_auth_error(self):
        for status_code in (401,):
            with (
                tempfile.TemporaryDirectory() as directory,
                patch(
                    "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                    return_value=Path(directory),
                ),
            ):
                jar = Cookies()
                jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
                response = MagicMock(spec=Response)
                response.status_code = status_code
                session = MagicMock(spec=AsyncSession)
                session.cookies = jar
                session.get = AsyncMock(return_value=_rotation_page())
                session.post = AsyncMock(return_value=response)
                raised: AuthError | None = None
                try:
                    await rotate_1psidts(session, base_psid="psid")
                except AuthError as exc:
                    raised = exc
                assert raised is not None
                assert str(status_code) in str(raised)

    async def test_forbidden_status_from_rotation_is_not_auth_error(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            jar = Cookies()
            jar.set("__Secure-1PSID", "psid", domain=".google.com", secure=True)
            response = MagicMock(spec=Response)
            response.status_code = 403
            response.raise_for_status = MagicMock(side_effect=HTTPError("403 Forbidden"))
            session = MagicMock(spec=AsyncSession)
            session.cookies = jar
            session.get = AsyncMock(return_value=_rotation_page())
            session.post = AsyncMock(return_value=response)
            raised: HTTPError | None = None
            try:
                await rotate_1psidts(session, base_psid="psid")
            except AuthError:
                raise AssertionError("unexpected AuthError") from None
            except HTTPError as exc:
                raised = exc
            assert raised is not None


class TestUploadAuth(unittest.IsolatedAsyncioTestCase):
    async def test_auth_status_from_upload_raises_auth_error(self):
        for status_code in (401,):
            response = MagicMock(spec=Response)
            response.status_code = status_code
            session = MagicMock(spec=AsyncSession)
            session.post = AsyncMock(return_value=response)
            raised: AuthError | None = None
            try:
                await upload_file(b"hello", client=session, push_id="feeds/test")
            except AuthError as exc:
                raised = exc
            assert raised is not None
            assert str(status_code) in str(raised)

    async def test_upload_sends_client_pctx_header_when_present(self):
        response = MagicMock(spec=Response)
        response.status_code = 200
        response.text = "/contrib_service/test"
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)

        await upload_file(
            b"hello",
            client=session,
            push_id="feeds/test",
            client_pctx="CgcSBWjK7pYx",
        )

        assert session.post.await_args is not None
        headers = session.post.await_args.kwargs["headers"]
        assert headers["X-Client-Pctx"] == "CgcSBWjK7pYx"
        assert headers["Push-ID"] == "feeds/test"
        assert headers["X-Tenant-Id"] == "bard-storage"
        assert session.post.await_args.kwargs["url"] == Endpoint.UPLOAD

    async def test_upload_uses_init_upload_url(self):
        response = MagicMock(spec=Response)
        response.status_code = 200
        response.text = "/contrib_service/test"
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)

        await upload_file(
            b"hello",
            client=session,
            push_id="feeds/test",
            upload_base_url="https://push.clients6.google.com/custom/upload/",
        )

        assert session.post.await_args is not None
        assert (
            session.post.await_args.kwargs["url"]
            == "https://push.clients6.google.com/custom/upload/"
        )

    async def test_forbidden_status_from_upload_is_not_auth_error(self):
        response = MagicMock(spec=Response)
        response.status_code = 403
        response.raise_for_status = MagicMock(side_effect=HTTPError("403 Forbidden"))
        session = MagicMock(spec=AsyncSession)
        session.post = AsyncMock(return_value=response)
        raised: HTTPError | None = None
        try:
            await upload_file(b"hello", client=session, push_id="feeds/test")
        except AuthError:
            raise AssertionError("unexpected AuthError") from None
        except HTTPError as exc:
            raised = exc
        assert raised is not None


class TestBrowserCacheLookup(unittest.IsolatedAsyncioTestCase):
    async def test_browser_cookies_use_the_stable_browser_cache_slot(self):
        browser_cookie_list = [
            {
                "name": "__Secure-1PSID",
                "value": "browser-psid",
                "domain": ".google.com",
                "path": "/",
            },
            {
                "name": "__Secure-1PSIDTS",
                "value": "browser-psidts",
                "domain": ".google.com",
                "path": "/",
            },
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
            patch(
                "gemini_webapi.utils.get_access_token.load_browser_cookies",
                return_value={"firefox": browser_cookie_list},
            ),
            patch(
                "gemini_webapi.utils.get_access_token._send_request",
                AsyncMock(return_value=_response(text='"SNlM0e":"token"')),
            ),
        ):
            session = await get_access_token({})
            try:
                assert session.cookie_source == "Browser (firefox)"
                assert session.base_psid is None
                assert session.cache_key == BROWSER_COOKIE_CACHE_KEY
            finally:
                await session.client.close()

    async def test_browser_cache_is_used_even_if_browser_cookies_changed(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "gemini_webapi.utils.rotate_1psidts.get_cookie_cache_dir",
                return_value=Path(directory),
            ),
        ):
            cached = Cookies()
            cached.set("__Secure-1PSID", "rotated-psid", domain=".google.com", secure=True)
            cached.set("__Secure-1PSIDTS", "cached-psidts", domain=".google.com", secure=True)
            save_cookies(cached, cache_key=BROWSER_COOKIE_CACHE_KEY)

            with (
                patch(
                    "gemini_webapi.utils.get_access_token.load_browser_cookies",
                    side_effect=AssertionError(
                        "Browser cookies should not be read when the stable cache is usable"
                    ),
                ),
                patch(
                    "gemini_webapi.utils.get_access_token._send_request",
                    AsyncMock(return_value=_response(text='"SNlM0e":"token"')),
                ) as send,
            ):
                session = await get_access_token({})
                try:
                    assert session.cookie_source == "Cache (browser)"
                    assert session.base_psid is None
                    assert session.cache_key == BROWSER_COOKIE_CACHE_KEY
                    sent_jar = send.call_args.args[1]
                    assert extract_cookie_value(sent_jar, "__Secure-1PSID") == "rotated-psid"
                    assert extract_cookie_value(sent_jar, "__Secure-1PSIDTS") == "cached-psidts"
                finally:
                    await session.client.close()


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
            patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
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

    async def test_auth_error_from_access_token_marks_unauthenticated(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with patch(
            "gemini_webapi.client.get_access_token",
            AsyncMock(side_effect=AuthError("rejected")),
        ):
            try:
                await client.init(auto_refresh=False)
            except AuthError:
                pass
            else:
                self.fail("init did not raise AuthError")

        assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_auth_error_from_init_rpc_marks_unauthenticated(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session()),
            ),
            patch.object(
                GeminiClient,
                "_init_rpc",
                AsyncMock(side_effect=AuthError("denied")),
            ),
            patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
        ):
            try:
                await client.init(auto_refresh=False)
            except AuthError:
                pass
            else:
                self.fail("init did not raise AuthError")

        assert client.account_status == AccountStatus.UNAUTHENTICATED
        assert client._running is False

    async def test_the_language_can_be_overridden(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session(language="vi")),
            ),
            patch.object(GeminiClient, "_init_rpc", AsyncMock()),
            patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
        ):
            await client.init(auto_refresh=False, language="en")

        assert client.language == "en"
        await client.close()

    async def test_init_forwards_timeout_to_access_token_fetch(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session()),
            ) as fetch,
            patch.object(GeminiClient, "_init_rpc", AsyncMock()),
            patch.object(GeminiClient, "_start_botguard_warmup", return_value=None),
        ):
            await client.init(auto_refresh=False, timeout=12.5)

        assert fetch.call_args.kwargs["timeout"] == 12.5
        await client.close()

    async def test_init_starts_botguard_before_first_request(self):
        client = GeminiClient(cookies="__Secure-1PSID=psid")
        provider = MagicMock()
        provider.available = True
        provider.start = AsyncMock()
        provider.close = AsyncMock()

        def ensure_botguard():
            client._botguard = provider
            return provider

        with (
            patch(
                "gemini_webapi.client.get_access_token",
                AsyncMock(return_value=_init_session()),
            ),
            patch.object(GeminiClient, "_init_rpc", AsyncMock()),
            patch.object(GeminiClient, "_ensure_botguard", side_effect=ensure_botguard),
        ):
            await client.init(auto_refresh=False)

        provider.start.assert_awaited_once()
        await client.close()
        provider.close.assert_awaited_once()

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


class TestBotGuardStartup(unittest.IsolatedAsyncioTestCase):
    async def test_initial_cookie_is_sent_over_stdin_not_env(self):
        class FakeStdin:
            def __init__(self):
                self.written = b""

            def write(self, data):
                self.written += data

            async def drain(self):
                return None

        class FakeStdout:
            async def readline(self):
                return b'{"ready": true}\n'

        class FakeStderr:
            async def readline(self):
                return b""

        class FakeProcess:
            returncode = None

            def __init__(self):
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()
                self.stderr = FakeStderr()

            async def wait(self):
                self.returncode = 0
                return 0

        process = FakeProcess()

        async def fake_exec(*args, **kwargs):
            return process

        provider = BotGuardProvider(
            "__Secure-1PSID=secret; SAPISID=sapisid",
            node="fake-node",
            proxy="http://user:pass@127.0.0.1:8080",
            locale="vi",
            timezone="Asia/Ho_Chi_Minh",
            user_agent="Matched Firefox UA",
        )
        try:
            with (
                patch.dict(
                    os.environ,
                    {
                        "GEMINI_BOTGUARD_PROXY": "http://env-proxy:8080",
                        "GEMINI_BOTGUARD_LOCALE": "en",
                        "GEMINI_BOTGUARD_TIMEZONE": "UTC",
                        "GEMINI_BOTGUARD_UA": "Env Chrome UA",
                        "GEMINI_BOTGUARD_URL": "https://example.com/",
                    },
                ),
                patch("asyncio.create_subprocess_exec", fake_exec),
            ):
                await provider.start()
        finally:
            await provider.close()

        assert b"secret" in process.stdin.written
        init_line = process.stdin.written.splitlines()[0]
        init_data = json.loads(init_line)
        assert init_data["method"] == "init"
        assert init_data["cookie"] == "__Secure-1PSID=secret; SAPISID=sapisid"
        assert init_data["proxy"] == "http://user:pass@127.0.0.1:8080"
        assert init_data["url"] == str(Endpoint.INIT)
        assert init_data["locale"] == "vi"
        assert init_data["timezone"] == "Asia/Ho_Chi_Minh"
        assert init_data["userAgent"] == "Matched Firefox UA"


class TestBotGuardUserAgent(unittest.TestCase):
    def test_impersonated_profiles_match_curl_cffi_ua(self):
        assert impersonated_user_agent("chrome100") == (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/100.0.4896.75 Safari/537.36"
        )
        assert impersonated_user_agent("chrome154") == (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/154.0.0.0 Safari/537.36"
        )
        assert impersonated_user_agent("firefox133") == (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:133.0) Gecko/20100101 Firefox/133.0"
        )
        assert impersonated_user_agent("edge101") == (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/101.0.4951.64 Safari/537.36 "
            "Edg/101.0.1210.47"
        )
        assert impersonated_user_agent("safari270") == (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 "
            "Safari/605.1.15"
        )
        assert impersonated_user_agent("tor145") == (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:128.0) Gecko/20100101 Firefox/128.0"
        )
        assert impersonated_user_agent("chrome") is not None
        assert impersonated_user_agent("not-a-profile") is None
        assert impersonated_user_agent(None) is None

    def test_identity_env_vars_are_ignored(self):
        with patch.dict(
            os.environ,
            {
                "GEMINI_BOTGUARD_PROXY": "http://env-proxy:8080",
                "GEMINI_BOTGUARD_LOCALE": "en",
                "GEMINI_BOTGUARD_TIMEZONE": "UTC",
                "GEMINI_BOTGUARD_UA": "Forced Chrome UA",
                "GEMINI_BOTGUARD_URL": "https://example.com/",
            },
        ):
            provider = BotGuardProvider(
                "__Secure-1PSID=psid",
                proxy="http://client-proxy:8080",
                locale="vi",
                timezone="Asia/Ho_Chi_Minh",
                user_agent="Matched Firefox UA",
            )
        assert provider.proxy == "http://client-proxy:8080"
        assert provider.locale == "vi"
        assert provider.timezone == "Asia/Ho_Chi_Minh"
        assert provider.user_agent == "Matched Firefox UA"
        assert provider.page_url == str(Endpoint.INIT)

    def test_client_passes_matched_firefox_user_agent_to_sidecar(self):
        with patch.dict(os.environ, {"GEMINI_BOTGUARD_UA": "Forced Chrome UA"}):
            client = GeminiClient(timezone="Asia/Ho_Chi_Minh")
            client.impersonate = "firefox133"
            provider = client._ensure_botguard()
        assert provider.user_agent == (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:133.0) Gecko/20100101 Firefox/133.0"
        )
        assert provider.locale == client.language
        assert provider.timezone == "Asia/Ho_Chi_Minh"


class TestBotGuardNodePath(unittest.TestCase):
    def test_node_path_accepts_project_or_node_modules_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            node_modules = project / "node_modules"
            node_modules.mkdir()
            assert _normalize_node_path(str(project)) == str(node_modules)
            assert _normalize_node_path(str(node_modules)) == str(node_modules)
            assert _normalize_node_path(None) is None


class TestUploadHelpers(unittest.TestCase):
    def test_filename_is_reduced_to_safe_basename(self):
        assert _sanitize_filename("../../dir//photo.png") == "photo.png"
        assert _sanitize_filename("C:\\temp\\photo.png") == "photo.png"
        for invalid in ("", ".", "..", "bad\r\nname.txt", 'bad"name.txt'):
            raised = False
            try:
                _sanitize_filename(invalid)
            except ValueError:
                raised = True
            assert raised

    def test_in_memory_media_magic_bytes_are_recognized(self):
        assert _sniff_extension(b"ID3\x03\x00\x00") == ".mp3"
        assert _sniff_extension(b"\xff\xfb\x90\x00") == ".mp3"
        assert _sniff_extension(b"RIFF\x00\x00\x00\x00WAVEfmt ") == ".wav"
        assert _sniff_extension(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ".webp"
        assert _sniff_extension(b"\x00\x00\x00\x18ftypisom") == ".mp4"
        assert _sniff_extension(b"OggS\x00\x02") == ".ogg"


class TestArtifacts(unittest.TestCase):
    def test_the_whole_artifact_suffix_is_removed(self):
        text = "before http://googleusercontent.com/image_generation_content/0_974 after"

        assert ARTIFACTS_RE.sub("", text) == "before  after"
