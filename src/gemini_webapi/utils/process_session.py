"""WebChannel ``processSession`` transport for Gemini's chat generation.

The web frontend opens a WebChannel session, sends a client-context frame
followed by a prompt frame, and receives length-prefixed protobuf frames on a
long-poll request.

This module implements that flow with the standard library plus ``curl_cffi``.
It deliberately keeps the protobuf shapes small and documented so future web
builds can be adapted quickly.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import random
import secrets
import time
import uuid
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from typing import Any

import msgspec
from curl_cffi.requests import AsyncSession, Response

from gemini_webapi.constants import QUOTA_ERROR_CODES, ErrorCode
from gemini_webapi.exceptions import (
    APIError,
    AuthError,
    ModelInvalidError,
    TemporarilyBlockedError,
    UsageLimitExceededError,
    format_recovery_time,
)
from gemini_webapi.types.availablemodel import AvailableModel
from gemini_webapi.types.media import MediaTool
from gemini_webapi.types.thinking import thinking_level_field
from gemini_webapi.utils.logger import logger
from gemini_webapi.utils.media_tools import ResolvedMediaSelection
from gemini_webapi.utils.model_header import (
    CLIENT_CAPABILITIES,
    ModelHeaderContext,
    build_model_headers,
)
from gemini_webapi.utils.parsing import extract_json_from_response
from gemini_webapi.utils.protobuf import encode_message, get_path, get_string, parse_message

_ORIGIN = "https://gemini.google.com"
_PROCESS_SESSION_PATH = "/v1/processSession"
_CONTEXT_TOKEN_LENGTH = 2600
_PRINTABLE_WS_TRANSLATE = str.maketrans("", "", "\r\n\t")


class WebChannelFrameParser:
    """Incrementally split Google's WebChannel ``length\\nJSON`` frames.

    The length is a byte count, so multi-byte payloads stay aligned.
    """

    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[Any]:
        self.buffer.extend(data)
        buf = self.buffer
        size = len(buf)
        pos = 0
        frames: list[Any] = []
        while pos < size:
            while pos < size and buf[pos] in (13, 10, 9, 32):
                pos += 1
            if pos >= size:
                break
            marker = buf.find(b"\n", pos)
            if marker == -1:
                break
            try:
                length = int(buf[pos:marker])
            except ValueError:
                # Unknown prefix (for example an anti-XSSI line). Drop the line.
                pos = marker + 1
                continue
            start = marker + 1
            end = start + length
            if end > size:
                break
            payload = bytes(buf[start:end])
            pos = end
            try:
                frames.append(msgspec.json.decode(payload))
            except msgspec.DecodeError:
                if data:
                    logger.debug(f"Ignoring malformed WebChannel frame of {len(payload)} bytes.")
        if pos:
            del buf[:pos]
        return frames


@dataclass(slots=True)
class ProcessSessionEvent:
    """One decoded event from a ``processSession`` streaming frame."""

    seq: int = 0
    cid: str = ""
    rid: str = ""
    rcid: str = ""
    text: str = ""
    model_id: str = ""
    model_name: str = ""
    done: bool = False
    conversation_token: str = ""
    candidate: list[Any] | None = None
    task_progress: list[dict[str, Any]] = dataclass_field(default_factory=list)
    raw: bytes = b""


class ProcessSessionClient:
    """A single WebChannel session bound to a ``GeminiClient`` HTTP session."""

    def __init__(
        self,
        client: AsyncSession,
        *,
        language: str,
        build_label: str | None,
        server_token: str | None,
        api_key: str | None,
        authuser: int = 0,
        timezone: str = "UTC",
        obfuscated_gaia_id: str | None = None,
        process_session_base_url: str | None = None,
        verbose: bool = False,
        personal_context_disabled: bool | None = False,
        memory_options_enabled: bool = True,
        auto_model_selection_enabled: bool = True,
    ) -> None:
        self.client = client
        self.language = language
        self.build_label = build_label
        self.server_token = server_token
        self.api_key = api_key
        self.authuser = authuser
        self.timezone = timezone
        self.obfuscated_gaia_id = obfuscated_gaia_id
        self.process_session_base_url = process_session_base_url
        self.verbose = verbose
        self.personal_context_disabled = personal_context_disabled
        self.memory_options_enabled = memory_options_enabled
        self.auto_model_selection_enabled = auto_model_selection_enabled
        self.sid: str | None = None
        self.gsessionid: str | None = None
        self.session_uuid = ""
        self.request_uuid = ""
        self._rid = random.randint(10000, 99999)
        self._closed = True
        self._end_sent = False
        # Google's WebChannel ``AID`` parameter is the last array id received
        # from the server on this channel (initialized from the bind ack):
        # every forward-channel POST and the back-channel GET carry it.
        self._last_aid = 0

    @property
    def connected(self) -> bool:
        return not self._closed and bool(self.sid and self.gsessionid)

    def _next_rid(self) -> int:
        self._rid += 1
        return self._rid

    @property
    def process_session_url(self) -> str:
        """``processSession`` URL built from the init-page base URL config."""
        if not self.process_session_base_url:
            raise APIError("processSession base URL is unavailable; initialize the client first.")
        return f"{self.process_session_base_url.rstrip('/')}{_PROCESS_SESSION_PATH}"

    def _cookie(self, name: str) -> str | None:
        return next(
            (cookie.value for cookie in self.client.cookies.jar if cookie.name == name), None
        )

    def _authorization(self) -> str:
        sapisid = self._cookie("SAPISID")
        if not sapisid:
            # Guest sessions have no SAPISID; the endpoint accepts them without
            # an Authorization header.
            return ""

        timestamp = int(time.time())
        user_identifier = f"{self.obfuscated_gaia_id} " if self.obfuscated_gaia_id else ""

        def digest(value: str) -> str:
            return hashlib.sha1(
                f"{user_identifier}{timestamp} {value} {_ORIGIN}".encode()
            ).hexdigest()

        parts = [f"SAPISIDHASH {timestamp}_{digest(sapisid)}_u"]
        for cookie_name, label in (
            ("__Secure-1PAPISID", "SAPISID1PHASH"),
            ("__Secure-3PAPISID", "SAPISID3PHASH"),
        ):
            if value := self._cookie(cookie_name):
                parts.append(f"{label} {timestamp}_{digest(value)}_u")
        return " ".join(parts)

    def _http_headers(self, model_headers: dict[str, str]) -> str:
        headers = {
            "X-Goog-AuthUser": str(self.authuser),
            "X-Goog-Api-Key": self.api_key or "",
            "X-Server-Token": self.server_token or "",
            **{key: value for key, value in model_headers.items() if key.endswith("-bin")},
            "X-WebChannel-Content-Type": "application/x-protobuf",
        }
        if authorization := self._authorization():
            headers = {"Authorization": authorization, **headers}
        return "\r\n".join(f"{key}:{value}" for key, value in headers.items() if value)

    def _base_headers(self) -> dict[str, str]:
        return {
            "Origin": _ORIGIN,
            "Referer": f"{_ORIGIN}/",
            "Accept": "*/*",
        }

    def _model_headers(
        self,
        model: AvailableModel,
        thinking_level: str | None = None,
        *,
        temporary: bool = False,
    ) -> dict[str, str]:
        ctx = ModelHeaderContext(
            model_id=model.model_id,
            model_number=model.model_number,
            capacity=model.capacity,
            capacity_field=model.capacity_field,
            thinking=model.thinking,
            thinking_level=thinking_level_field(thinking_level),
            temporary=temporary,
            language=self.language,
            build_label=self.build_label,
            session_uuid=self.session_uuid,
            request_uuid=self.request_uuid,
            timezone=self.timezone,
            capability_ids=model.capability_ids or list(CLIENT_CAPABILITIES),
            slug=model.slug or None,
        )
        return build_model_headers(ctx)

    async def connect(
        self,
        model: AvailableModel,
        *,
        thinking_level: str | None = None,
        temporary: bool = False,
    ) -> None:
        """Open a WebChannel session and capture its SID/gsessionid."""
        if self.connected:
            return

        self.session_uuid = str(uuid.uuid4()).upper()
        self.request_uuid = str(uuid.uuid4()).upper()
        self._rid = random.randint(10000, 99999)
        model_headers = self._model_headers(model, thinking_level, temporary=temporary)
        http_headers = self._http_headers(model_headers)
        params = {
            "VER": "8",
            "RID": str(self._next_rid()),
            "CVER": "22",
            "X-HTTP-Session-Id": "gsessionid",
            "$httpHeaders": http_headers,
            "zx": _zx(),
            "t": "1",
        }
        response = await self.client.post(
            self.process_session_url,
            params=params,
            headers={
                **self._base_headers(),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"count": "0"},
        )
        _raise_for_status(response, "bind failed")

        self.sid = _extract_sid(response.text)
        self.gsessionid = response.headers.get("x-http-session-id")
        if not self.sid or not self.gsessionid:
            raise APIError("processSession bind response did not contain SID/gsessionid")
        self._closed = False
        self._end_sent = False
        try:
            bind_aid = _max_array_id(extract_json_from_response(response.text))
        except Exception:
            bind_aid = None
        self._last_aid = bind_aid if bind_aid is not None else 0
        if self.verbose:
            logger.debug(f"processSession connected (RID={self._rid}, SID={self.sid[:8]}...)")

    def _update_last_aid(self, frame: Any) -> None:
        """Track the latest WebChannel array id received from the server."""
        aid = _max_array_id(frame)
        if aid is not None and aid > self._last_aid:
            self._last_aid = aid

    async def _post_frames(self, frames: list[bytes], *, offset: int, aid: int) -> None:
        if not self.sid or not self.gsessionid:
            raise APIError("processSession is not connected")

        params = {
            "VER": "8",
            "gsessionid": self.gsessionid,
            "SID": self.sid,
            "RID": str(self._next_rid()),
            "AID": str(aid),
            "zx": _zx(),
            "t": "1",
        }
        data = {"count": str(len(frames)), "ofs": str(offset)}
        for index, frame in enumerate(frames):
            data[f"req{index}___data__"] = base64.b64encode(frame).decode("ascii")
        response = await self.client.post(
            self.process_session_url,
            params=params,
            headers={
                **self._base_headers(),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data=data,
        )
        _raise_for_status(response, f"frame {offset} failed")
        if self.verbose:
            logger.debug(
                f"processSession frame {offset} ack: {response.text[:200]!r} "
                f"(AID={aid}, ofs={offset}, count={len(frames)})"
            )

    async def _post_frame(self, *, offset: int, aid: int, payload: bytes) -> None:
        await self._post_frames([payload], offset=offset, aid=aid)

    def _context_payload(
        self,
        model: AvailableModel,
        chat_metadata: list[Any] | None,
        temporary: bool,
        thinking_level: str | None = None,
        *,
        turn_index: int = 0,
        conversation_token: str = "",
        attachments: list[dict[str, str]] | None = None,
        prompt: str = "",
        media_selection: ResolvedMediaSelection | None = None,
        botguard_response: str | None = None,
        botguard_salt: str | None = None,
        edit: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
    ) -> bytes:
        context_token = f"!{secrets.token_urlsafe(_CONTEXT_TOKEN_LENGTH)}"
        request_id = self.request_uuid or str(uuid.uuid4()).upper()
        cid = str(chat_metadata[0] or "") if chat_metadata else ""

        is_deep_research = bool(media_selection and media_selection.tool == MediaTool.DEEP_RESEARCH)
        prompt_in_meta = bool((media_selection and media_selection.prompt_in_meta) or edit)

        app_info = {
            1: 1,
            2: model.model_id,
            3: self.language,
            4: request_id,
            5: self._conversation_flags(media_selection),
        }
        conversation = {
            1: self._conversation_meta(
                prompt_in_meta=prompt_in_meta,
                prompt=prompt,
                attachments=attachments,
                is_deep_research=is_deep_research,
                media_selection=media_selection,
            ),
            2: {1: self.language},
            7: {1: 0},
            8: 1,
            11: 1,
            12: 0,
            16: {7: b"\x9b\x04"},
            19: 0,
            23: {8: self._conversation_flags(media_selection)},
            28: 1,
            31: bytes([4, 52, 27, 28, 48, 16, 19, 12, 41]),
            42: {1: 1 if self.memory_options_enabled else 2},
            50: media_selection.mode if media_selection else (40 if task_mode else 0),
            54: 0,
            60: request_id,
            62: b"",
            69: 1,
            92: 1 if self.auto_model_selection_enabled else 0,
            97: 0,
            99: 1,
        }
        self._apply_conversation_features(
            conversation,
            model,
            cid=cid,
            temporary=temporary,
            thinking_level=thinking_level,
            task_mode=task_mode,
            edit=edit,
            is_deep_research=is_deep_research,
            media_selection=media_selection,
        )
        conversation[4] = botguard_response or context_token
        conversation[5] = botguard_salt or secrets.token_hex(16)
        self._apply_turn_reference(
            conversation,
            cid=cid,
            turn_index=turn_index,
            conversation_token=conversation_token,
            edit=edit,
            task_mode=task_mode,
            edit_parent_rid=edit_parent_rid,
            edit_parent_rcid=edit_parent_rcid,
        )

        message = {
            1: {
                1: app_info,
                2: 0,
                8: {
                    5: {1: conversation, 4: 1},
                },
            }
        }
        return encode_message(message)

    @staticmethod
    def _conversation_flags(
        media_selection: ResolvedMediaSelection | None,
    ) -> dict[int, Any]:
        flags: dict[int, Any] = {1: 1, 5: 1}
        if media_selection and media_selection.flag is not None:
            flags[3] = bytes([media_selection.flag])
        return flags

    @staticmethod
    def _conversation_meta(
        *,
        prompt_in_meta: bool,
        prompt: str,
        attachments: list[dict[str, str]] | None,
        is_deep_research: bool,
        media_selection: ResolvedMediaSelection | None,
    ) -> dict[int, Any]:
        conversation_meta: dict[int, Any] = {1: b"", 2: 0, 7: 0}
        if prompt_in_meta:
            conversation_meta[1] = prompt
        if attachments:
            conversation_meta[4] = [_attachment_message(attachment) for attachment in attachments]
        if is_deep_research:
            conversation_meta[10] = {7: b""}
        if media_selection and media_selection.tool in (
            MediaTool.IMAGE,
            MediaTool.VIDEO,
            MediaTool.MUSIC,
        ):
            option_message: dict[int, Any] = {
                **media_selection.option_fields,
                11: 3,
            }
            conversation_meta[10] = {7: option_message}
        return conversation_meta

    def _apply_conversation_features(
        self,
        conversation: dict[int, Any],
        model: AvailableModel,
        *,
        cid: str,
        temporary: bool,
        thinking_level: str | None,
        task_mode: bool,
        edit: bool,
        is_deep_research: bool,
        media_selection: ResolvedMediaSelection | None,
    ) -> None:
        if self.personal_context_disabled is not None:
            # Temporary chats never disable personal context.
            conversation[68] = 0 if temporary or not self.personal_context_disabled else 1
        if thinking_level is not None or model.thinking:
            conversation[81] = thinking_level_field(thinking_level)
        elif task_mode and cid and not edit:
            # Task follow-up turns use the default low thinking level.
            conversation[81] = thinking_level_field(None)
        if temporary:
            conversation[46] = 1
        if is_deep_research:
            conversation[55] = {1: {1: {1: b"\x01"}}}
            conversation[56] = {1: b"\x01"}
        elif media_selection and media_selection.tool in (
            MediaTool.IMAGE,
            MediaTool.VIDEO,
            MediaTool.MUSIC,
        ):
            conversation[55] = b""
            conversation[56] = (
                {1: media_selection.feature_bytes} if media_selection.feature_ids else b""
            )
        elif edit:
            conversation[56] = b""
        if model.mode_category:
            conversation[80] = model.mode_category

    @staticmethod
    def _apply_turn_reference(
        conversation: dict[int, Any],
        *,
        cid: str,
        turn_index: int,
        conversation_token: str,
        edit: bool,
        task_mode: bool,
        edit_parent_rid: str,
        edit_parent_rcid: str,
    ) -> None:
        if edit:
            # Edit-prompt requests carry the conversation id in field 3 with
            # empty metadata containers, omit turn index 18, and mark the
            # branch request with field 73=2.
            if cid:
                conversation[3] = {
                    1: cid,
                    2: edit_parent_rid or {},
                    3: edit_parent_rcid or {},
                    10: conversation_token or {},
                }
            conversation[73] = 2
        else:
            conversation[18] = {1: {1: turn_index}}
            if task_mode and not cid:
                conversation[84] = 1
            if cid:
                conversation[72] = {1: cid, 8: conversation_token or {}}

    def _prompt_payload(
        self,
        prompt: str,
        attachments: list[dict[str, str]] | None = None,
        skill_ids: list[str] | None = None,
    ) -> bytes:
        prompt_meta: dict[int, Any] = {1: prompt}
        resources: dict[int, Any] = {}
        if skill_ids:
            resources[1] = skill_ids
        if attachments:
            resources[3] = [_attachment_message(attachment) for attachment in attachments]
        if resources:
            prompt_meta[3] = resources
        return encode_message({2: {1: 1, 9: prompt_meta}})

    def _end_payload(self) -> bytes:
        return encode_message({4: {1: 1}})

    async def open_stream(self) -> Any:
        """Open the long-poll GET and return the streaming response context manager."""
        if not self.sid or not self.gsessionid:
            raise APIError("processSession is not connected")

        params = {
            "gsessionid": self.gsessionid,
            "VER": "8",
            "RID": "rpc",
            "SID": self.sid,
            "AID": str(self._last_aid),
            "CI": "0",
            "TYPE": "xmlhttp",
            "zx": _zx(),
            "t": "1",
        }
        return self.client.stream(
            "GET",
            self.process_session_url,
            params=params,
            headers=self._base_headers(),
        )

    async def send_context(
        self,
        model: AvailableModel,
        chat_metadata: list[Any] | None,
        *,
        temporary: bool = False,
        thinking_level: str | None = None,
        turn_index: int = 0,
        conversation_token: str = "",
        attachments: list[dict[str, str]] | None = None,
        prompt: str = "",
        media_selection: ResolvedMediaSelection | None = None,
        botguard_response: str | None = None,
        botguard_salt: str | None = None,
        edit: bool = False,
        task_mode: bool = False,
        edit_parent_rid: str = "",
        edit_parent_rcid: str = "",
        prompt_payload: bytes | None = None,
    ) -> None:
        """Post the context frame first, in the order the web UI uses.

        When ``prompt_payload`` is supplied, the web frontend coalesces the
        context and prompt frames into one ``count=2&ofs=0`` POST (used for
        edit-prompt, task creation, and prompt-in-meta media turns).
        """
        context = self._context_payload(
            model,
            chat_metadata,
            temporary,
            thinking_level,
            turn_index=turn_index,
            conversation_token=conversation_token,
            attachments=attachments,
            prompt=prompt,
            media_selection=media_selection,
            botguard_response=botguard_response,
            botguard_salt=botguard_salt,
            edit=edit,
            task_mode=task_mode,
            edit_parent_rid=edit_parent_rid,
            edit_parent_rcid=edit_parent_rcid,
        )
        if prompt_payload is not None:
            await self._post_frames([context, prompt_payload], offset=0, aid=self._last_aid)
        else:
            await self._post_frame(offset=0, aid=self._last_aid, payload=context)

    def prompt_payload(
        self,
        prompt: str,
        attachments: list[dict[str, str]] | None = None,
        skill_ids: list[str] | None = None,
    ) -> bytes:
        """Build the prompt frame posted after the stream opens."""
        return self._prompt_payload(prompt, attachments, skill_ids)

    async def send_end(self) -> None:
        if self._end_sent:
            return
        await self._post_frame(offset=2, aid=self._last_aid, payload=self._end_payload())
        self._end_sent = True

    async def close(self) -> None:
        """Terminate the WebChannel session. Idempotent and safe after failures."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.sid and self.gsessionid:
                params = {
                    "VER": "8",
                    "gsessionid": self.gsessionid,
                    "SID": self.sid,
                    "RID": str(self._next_rid()),
                    "TYPE": "terminate",
                    "zx": _zx(),
                    "t": "1",
                }
                await self.client.post(
                    self.process_session_url,
                    params=params,
                    headers=self._base_headers(),
                    timeout=10,
                )
        except Exception as exc:
            if self.verbose:
                logger.debug(f"processSession terminate failed: {exc}")
        finally:
            self.sid = None
            self.gsessionid = None

    @staticmethod
    def _stream_timeout(
        *,
        first: bool,
        done_seen: bool,
        first_frame_timeout: float,
        idle_timeout: float,
        last_progress: float,
    ) -> float:
        if done_seen:
            # After the completion frame the server sends a trailing metadata
            # frame carrying the conversation token. Give it a short grace
            # window, then finish the WebChannel turn.
            grace = min(3.0, idle_timeout)
            return max(0.1, grace - (time.monotonic() - last_progress))
        if first:
            return first_frame_timeout
        return max(0.1, idle_timeout - (time.monotonic() - last_progress))

    async def stream(
        self,
        *,
        idle_timeout: float = 120.0,
        first_frame_timeout: float = 120.0,
        prompt_payload: bytes | None = None,
    ) -> AsyncGenerator[ProcessSessionEvent, None]:
        """Open the long-poll response, send the prompt, then yield decoded events."""
        stream_context = await self.open_stream()
        async with stream_context as response:
            _raise_for_status(response, "stream failed")
            if prompt_payload is not None:
                await self._post_frame(offset=1, aid=self._last_aid, payload=prompt_payload)

            parser = WebChannelFrameParser()
            chunk_iterator = response.aiter_content().__aiter__()
            first = True
            done_seen = False
            last_seq = -1
            last_progress = time.monotonic()
            while True:
                timeout = self._stream_timeout(
                    first=first,
                    done_seen=done_seen,
                    first_frame_timeout=first_frame_timeout,
                    idle_timeout=idle_timeout,
                    last_progress=last_progress,
                )
                try:
                    chunk = await asyncio.wait_for(chunk_iterator.__anext__(), timeout=timeout)
                except StopAsyncIteration:
                    await self._finish_stream()
                    break
                except TimeoutError:
                    if self.verbose:
                        logger.debug(
                            f"processSession stream idle for {timeout:.1f}s; stopping read loop."
                        )
                    await self._finish_stream()
                    if not done_seen:
                        raise APIError(
                            f"processSession stream timed out after {timeout:.1f}s "
                            "before the turn completed.",
                            retryable=True,
                        ) from None
                    break

                first = False
                data = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
                if self.verbose:
                    logger.debug(f"processSession raw chunk: {len(data)} bytes")
                    logger.debug(f"processSession raw chunk text: {data[:120]!r}")
                frames = parser.feed(data)
                if self.verbose:
                    logger.debug(f"processSession parsed frames: {len(frames)}")
                for frame in frames:
                    _raise_if_error(frame)
                    if _frame_closes(frame):
                        await self._finish_stream()
                        return
                    self._update_last_aid(frame)
                    event = _decode_frame(frame)
                    if event is None or event.seq <= last_seq:
                        # Handshake/noop/keepalive frames must not extend the
                        # idle window; otherwise 30s server noops keep the
                        # stream open forever. They still advance ``AID``.
                        continue
                    last_seq = event.seq
                    last_progress = time.monotonic()
                    if self.verbose:
                        logger.debug(
                            f"processSession frame seq={event.seq} "
                            f"text={len(event.text)} cid={event.cid} "
                            f"rid={event.rid} rcid={event.rcid} done={event.done}"
                        )
                    yield event
                    if event.done:
                        done_seen = True
                    if done_seen and await self._complete_turn_if_ready(event):
                        return

    async def _complete_turn_if_ready(self, event: ProcessSessionEvent) -> bool:
        """Send the end frame after done+token, then terminate like the web UI."""
        if not event.conversation_token:
            return False
        if not self._end_sent:
            try:
                await self.send_end()
            except AuthError:
                raise
            except Exception as exc:
                if self.verbose:
                    logger.debug(f"processSession end frame failed: {exc}")
        if not self._end_sent:
            return False
        # The web frontend waits for the trailing metadata frame after ``done``
        # (carrying the next conversation token), sends the end frame, and then
        # terminates the WebChannel as soon as it is acknowledged.
        await self._finish_stream()
        return True

    async def _finish_stream(self) -> None:
        """Finish the turn the way the web UI does: end frame, then terminate.

        The long-poll GET only closes after the terminate request, so the
        terminate has to be sent while the stream context is still open.
        """
        try:
            await self.send_end()
        except AuthError:
            raise
        except Exception as exc:
            if self.verbose:
                logger.debug(f"processSession end frame failed: {exc}")
        finally:
            await self.close()


def _attachment_message(attachment: dict[str, str]) -> dict[int, Any]:
    """Build the attachment descriptor used by both context and prompt frames."""
    return {
        1: {
            1: attachment["url"],
            2: 3,
            4: attachment["mime_type"],
            5: attachment["uuid"],
        },
        2: attachment["filename"],
        9: {1: 0},
    }


def _zx() -> str:
    """Return a random WebChannel cache-buster in the same shape the web UI uses."""
    return base64.b32encode(secrets.token_bytes(10)).decode("ascii").lower().rstrip("=")


def _extract_sid(text: str) -> str | None:
    """Find the WebChannel SID in a bind response."""
    try:
        frames = extract_json_from_response(text)
    except Exception:
        return None

    def search(node: Any) -> str | None:
        if isinstance(node, list):
            for item in node:
                if (
                    isinstance(item, list)
                    and len(item) >= 2
                    and item[0] == "c"
                    and isinstance(item[1], str)
                ):
                    return item[1]
                if found := search(item):
                    return found
        return None

    return search(frames)


def _max_array_id(node: Any) -> int | None:
    """Return the highest WebChannel array id in decoded JSON frames."""
    if not isinstance(node, list):
        return None
    if len(node) >= 2 and isinstance(node[0], int) and isinstance(node[1], list):
        return node[0]
    highest: int | None = None
    for item in node:
        found = _max_array_id(item)
        if found is not None and (highest is None or found > highest):
            highest = found
    return highest


_ERROR_CODE_BY_NAME = {name: int(code) for name, code in ErrorCode.__members__.items()}
_RESET_TIME_KEYS = (
    "nextResetTime",
    "next_reset_time",
    "nextResetTimestamp",
    "resetTime",
    "reset_time",
    "quotaResetTime",
)


def _parse_reset_time(value: Any) -> Any:
    """Parse a server next-reset timestamp into an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if seconds > 1e12:  # milliseconds
            seconds /= 1000.0
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        iso = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(iso)
            return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            try:
                return _parse_reset_time(float(text))
            except ValueError:
                return text
    if isinstance(value, dict):
        if "seconds" in value:
            seconds = float(value.get("seconds") or 0)
            nanos = float(value.get("nanos") or 0)
            return datetime.fromtimestamp(seconds + nanos / 1e9, tz=UTC)
        for key in _RESET_TIME_KEYS:
            if key in value:
                parsed = _parse_reset_time(value[key])
                if parsed is not None:
                    return parsed
    return None


def _find_reset_time(node: Any) -> Any:
    """Find a next-reset timestamp anywhere in an error detail payload."""
    if isinstance(node, dict):
        for key in _RESET_TIME_KEYS:
            if key in node:
                parsed = _parse_reset_time(node[key])
                if parsed is not None:
                    return parsed
        # Error details may wrap the timestamp under the DailyLimitReachedErrorInfo
        # extension key(s): bardErrorInfoExtension / [assistant...extension].
        for key, value in node.items():
            if isinstance(value, (dict, list)) or (
                isinstance(value, str)
                and ("extension" in key.lower() or "DailyLimitReached" in key)
            ):
                parsed = _find_reset_time(value)
                if parsed is not None:
                    return parsed
    elif isinstance(node, list):
        for item in node:
            parsed = _find_reset_time(item)
            if parsed is not None:
                return parsed
    return None


def _normalize_error_code(code: Any) -> int | str | None:
    if isinstance(code, bool):
        return None
    if isinstance(code, int):
        return code
    if isinstance(code, str):
        text = code.strip()
        if not text:
            return None
        if text in _ERROR_CODE_BY_NAME:
            return _ERROR_CODE_BY_NAME[text]
        return int(text) if text.isdigit() else text
    return None


def _is_quota_error(code: Any, message: str) -> bool:
    if isinstance(code, int) and code in {int(c) for c in QUOTA_ERROR_CODES}:
        return True
    if isinstance(code, str):
        upper = code.upper()
        if "QUOTA" in upper or "LIMIT_REACHED" in upper or "USAGE_LIMIT" in upper:
            return True
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in (
            "usage limit",
            "quota exceeded",
            "out of quota",
            "limit reached",
            "quota limit",
        )
    )


def _raise_for_status(response: Response, action: str) -> None:
    """Translate a non-200 processSession HTTP response into a typed error."""
    if response.status_code == 200:
        return
    if response.status_code == 401:
        raise AuthError(
            f"processSession authentication failed: {action} (status {response.status_code})"
        )
    raise APIError(
        f"processSession {action} with status {response.status_code}",
        status_code=response.status_code,
        response=response,
    )


def _raise_generation_error(
    code: Any, message: str, *, reset_time: Any = None, code_name: str = ""
) -> None:
    """Map known generation error codes/reasons to typed exceptions."""
    normalized_code = _normalize_error_code(code)
    if _is_quota_error(normalized_code, message):
        recovery = format_recovery_time(reset_time)
        code_label = code_name or (
            ErrorCode(normalized_code).name
            if isinstance(normalized_code, int) and normalized_code in ErrorCode._value2member_map_
            else str(normalized_code)
        )
        logger.error(
            f"Usage limit exceeded ({code_label}): {message}"
            + (f" | Recovery time: {recovery}" if recovery else " | Recovery time: unknown")
        )
        raise UsageLimitExceededError(message, code=normalized_code, reset_time=reset_time)
    if isinstance(normalized_code, int):
        if normalized_code in (ErrorCode.MODEL_INCONSISTENT, ErrorCode.MODEL_HEADER_INVALID):
            raise ModelInvalidError(message)
        if normalized_code == ErrorCode.IP_TEMPORARILY_BLOCKED:
            raise TemporarilyBlockedError(message)
        if normalized_code == ErrorCode.TEMPORARY_ERROR_1013:
            raise APIError(message)
    lowered = message.lower()
    if "temporarily blocked" in lowered or "rate limit" in lowered:
        raise TemporarilyBlockedError(message)
    if "model is inconsistent" in lowered or ("model header" in lowered and "invalid" in lowered):
        raise ModelInvalidError(message)


def _raise_if_error(frame: Any) -> None:
    """Raise a typed error when a frame carries a WebChannel status error."""

    def handle_error(error: dict[str, Any]) -> None:
        code = error.get("code")
        message = str(error.get("message") or "")
        details = error.get("details")
        if not isinstance(details, list):
            details = error.get("errorDetails")
        reason = ""
        code_name = ""
        detail_message = ""
        reset_time = _find_reset_time(error)
        if isinstance(details, list):
            for detail in details:
                if isinstance(detail, dict):
                    reason = reason or str(detail.get("reason") or "")
                    if detail.get("code") is not None:
                        code = detail.get("code")
                    code_name = str(detail.get("code") or code_name or "")
                    visible = detail.get("userVisibleErrorMessage") or detail.get("message")
                    if isinstance(visible, str) and visible.strip():
                        detail_message = visible.strip()
                    parsed_reset = _find_reset_time(detail)
                    if parsed_reset is not None:
                        reset_time = parsed_reset
                elif isinstance(detail, list):
                    # JSON error detail shape used by batchexecute:
                    # ["type.googleapis.com/...BardErrorInfo", [code, null, msg]]
                    for nested in detail:
                        if isinstance(nested, list) and nested:
                            if isinstance(nested[0], (int, str)):
                                code = nested[0]
                                code_name = str(nested[0])
                            if len(nested) > 2 and isinstance(nested[2], str):
                                detail_message = nested[2]
                    parsed_reset = _find_reset_time(detail)
                    if parsed_reset is not None:
                        reset_time = parsed_reset
                elif isinstance(detail, str):
                    reason = reason or detail
        for key in ("userVisibleErrorMessage", "message"):
            value = error.get(key)
            if isinstance(value, str) and value.strip() and not detail_message:
                detail_message = value.strip()
        text = detail_message or message or reason or "processSession request failed"
        normalized_code = _normalize_error_code(code)
        if normalized_code == 401:
            raise AuthError(f"processSession authentication failed: {text}")
        _raise_generation_error(code, text, reset_time=reset_time, code_name=code_name)
        raise APIError(f"processSession failed ({code}): {text}")

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            error = node.get("error")
            if isinstance(error, dict):
                handle_error(error)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(frame)


def _frame_closes(frame: Any) -> bool:
    """Whether a frame asks the client to close the WebChannel."""
    if isinstance(frame, list):
        if len(frame) >= 2 and frame[0] == 2 and isinstance(frame[1], list) and "close" in frame[1]:
            return True
        return any(_frame_closes(item) for item in frame)
    return False


def _decode_frame(frame: Any) -> ProcessSessionEvent | None:
    """Decode one WebChannel frame into ids/text, or return ``None`` for noop frames."""
    seq = 0
    payloads: list[Any] = []

    def collect(node: Any) -> None:
        nonlocal seq
        if isinstance(node, list):
            if len(node) >= 2 and isinstance(node[0], int) and isinstance(node[1], list):
                seq = max(seq, node[0])
                payloads.append(node[1])
                return
            for item in node:
                collect(item)
        elif isinstance(node, dict):
            for item in node.values():
                collect(item)
        elif isinstance(node, str):
            payloads.append(node)

    collect(frame)
    if not payloads:
        return None

    event = ProcessSessionEvent(seq=seq)
    for payload in payloads:
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, str):
                    _decode_payload_string(item, event)
        elif isinstance(payload, str):
            _decode_payload_string(payload, event)

    if not any(
        [
            event.cid,
            event.rid,
            event.rcid,
            event.text,
            event.model_id,
            event.candidate,
            event.task_progress,
            event.done,
            event.conversation_token,
        ]
    ):
        return None
    return event


def _decode_payload_string(value: str, event: ProcessSessionEvent) -> None:
    if value in {"noop", "CgA="}:
        return

    # Fast path: identifiers often appear as plain text in frames 3/4.
    for prefix in ("c_", "rc_", "r_"):
        for token in _find_tokens(value, prefix):
            if prefix == "c_":
                event.cid = token
            elif prefix == "rc_":
                event.rcid = token
            else:
                event.rid = token

    if len(value) < 24:
        return
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception:
        return

    try:
        message = parse_message(raw)
    except ValueError:
        return

    # Resolve the response container once; every field lookup below would
    # otherwise re-parse the same nested protobuf bytes from the root message.
    container = get_path(message, [2, 7, 1, 4, 4])
    if not isinstance(container, dict):
        event.raw = raw
        return

    candidate_message = get_path(container, [5])
    text = get_string(candidate_message, [2, 1]) if isinstance(candidate_message, dict) else ""
    if not text:
        text = get_string(container, [27, 1, 2, 3])
    if text:
        event.text = text

    if model_id := get_string(container, [40]):
        event.model_id = model_id
    if model_name := get_string(container, [43]):
        event.model_name = model_name
    if conversation_token := get_string(container, [26]):
        event.conversation_token = conversation_token

    # Candidate proto field 5 mirrors the JSPB candidate array. Convert it back
    # to that shape so the shared rich-content parsers work unchanged.
    if isinstance(candidate_message, dict) and candidate_message:
        candidate = _candidate_to_jspb(candidate_message)
        event.candidate = candidate
        if candidate_text := _jspb_string(candidate, [1, 0]):
            event.text = candidate_text
        if candidate_rcid := _jspb_string(candidate, [0]):
            event.rcid = candidate_rcid

    # Candidate field 9.1 is the completion status: 1 while streaming,
    # 2 when the turn is complete.
    if isinstance(candidate_message, dict) and get_path(candidate_message, [9, 1]) == 2:
        event.done = True

    for path, attr in (([2, 1], "cid"), ([2, 2], "rid")):
        if found := get_string(container, path):
            setattr(event, attr, found)
    if isinstance(candidate_message, dict) and (found := get_string(candidate_message, [1])):
        event.rcid = found

    if progress := _extract_task_progress(message, container=container):
        event.task_progress = progress

    event.raw = raw


def _proto_messages(value: Any) -> list[dict[int, Any]]:
    """Normalize a protobuf field value (bytes / dict / repeated list)."""
    items = value if isinstance(value, list) else [value]
    out: list[dict[int, Any]] = []
    for item in items:
        if isinstance(item, (bytes, bytearray, memoryview)):
            try:
                item = parse_message(bytes(item))
            except ValueError:
                continue
        if isinstance(item, dict) and item:
            out.append(item)
    return out


def _proto_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return ""
    if isinstance(value, list):
        return _proto_text(value[0]) if value else ""
    return ""


def _extract_task_progress(
    message: dict[int, Any], *, container: dict[int, Any] | None = None
) -> list[dict[str, Any]]:
    """Extract processSession streaming task progress from root field 7."""
    if container is None:
        container = get_path(message, [2, 7, 1, 4, 4])
    if not isinstance(container, dict):
        return []
    progress = get_path(container, [7])
    if not isinstance(progress, dict):
        return []
    events: list[dict[str, Any]] = []
    for container in _proto_messages(progress.get(13)):
        steps: list[dict[str, Any]] = []
        for step in _proto_messages(container.get(3)):
            kind = step.get(2)
            title = _proto_text(step.get(3))
            if title or isinstance(kind, int):
                steps.append(
                    {
                        "kind": kind if isinstance(kind, int) else None,
                        "title": title,
                    }
                )
        cid_ref = _proto_messages(container.get(5))
        cid = _proto_text(cid_ref[0].get(2)) if cid_ref else ""
        result_ref = _proto_messages(container.get(15))
        response_id = ""
        response_text = ""
        if result_ref:
            response_id = _proto_text(result_ref[0].get(1))
            response_text = _proto_text(result_ref[0].get(2))
        events.append(
            {
                "steps": steps,
                "summary": _proto_text(container.get(4)),
                "conversation_id": cid,
                "title": _proto_text(container.get(9)),
                "description": _proto_text(container.get(10)),
                "completed": bool(container.get(14)),
                "response_id": response_id,
                "response_text": response_text,
            }
        )
    return events


def _jspb_string(container: list[Any], path: list[int]) -> str:
    value: Any = container
    for index in path:
        if not isinstance(value, list) or not (0 <= index < len(value)):
            return ""
        value = value[index]
    return value if isinstance(value, str) else ""


def _as_message(value: Any) -> dict[int, Any] | None:
    if isinstance(value, (bytes, bytearray)):
        try:
            return parse_message(bytes(value))
        except ValueError:
            return None
    if isinstance(value, dict):
        return value
    return _as_message(value[0]) if isinstance(value, list) and value else None


def _repeated_jspb(value: Any) -> list[Any]:
    if isinstance(value, list):
        return [_jspb_value(item) for item in value]
    return [_jspb_value(value)]


def _repeated_message_jspb(value: Any, schema: dict[int, Any] | None = None) -> list[Any]:
    if isinstance(value, list):
        return [_force_message(item, schema) for item in value]
    return [_force_message(value, schema)]


# Known nested protobuf fields must be parsed as messages explicitly: a nested
# message whose bytes happen to be printable UTF-8 (for example a text payload
# of 32 characters, encoded with tag 0x0a and length byte 0x20) must not be
# mistaken for plain text.
_CANDIDATE_SCHEMA: dict[int, Any] = {
    2: {},  # text container {1: text}
    9: {},  # completion status
    13: {},  # rich content (converted separately below)
    31: {},  # research document / attachment container
    38: {1: {}},  # thoughts: message -> message -> text
}
_RICH_CONTENT_SCHEMA: dict[int, Any] = {
    2: {},  # web images
    7: {},  # progress
    8: {},  # generated images
    44: {},  # citations groups
    56: {},  # research plan
    57: {},  # research plan alternate
    60: {},  # video
    87: {},  # media
}


def _rich_content_to_jspb(rich: dict[int, Any]) -> list[Any]:
    """Convert candidate field 13 to the JSPB rich-content array layout.

    The response parsers index the rich-content block with 0-based JSPB indexes
    (proto field N maps to index N-1). Fields the parser iterates over are kept
    as arrays even when the protobuf carries a single entry.
    """
    result = _message_to_jspb(rich, _RICH_CONTENT_SCHEMA)

    def ensure_index(index: int) -> None:
        while len(result) <= index:
            result.append(None)

    if (raw := rich.get(2)) is not None:
        ensure_index(1)
        result[1] = _repeated_message_jspb(raw)  # web images

    if (raw := rich.get(8)) is not None:
        container = _as_message(raw)
        if container is not None:
            images = _message_to_jspb(container)
            while len(images) < 1:
                images.append(None)
            if (img_raw := container.get(1)) is not None:
                images[0] = _repeated_message_jspb(img_raw)
            ensure_index(7)
            result[7] = images  # generated images

    if (raw := rich.get(44)) is not None:
        ensure_index(43)
        result[43] = _repeated_message_jspb(raw)  # citations groups

    if (raw := rich.get(56)) is not None:
        plan = _as_message(raw)
        if plan is not None:
            payload = _message_to_jspb(plan)
            while len(payload) < 6:
                payload.append(None)
            if (steps := plan.get(2)) is not None:
                payload[1] = _repeated_message_jspb(steps)
            if (modify := plan.get(6)) is not None:
                payload[5] = _repeated_message_jspb(modify)
            ensure_index(55)
            result[55] = payload
        else:
            ensure_index(55)
            result[55] = _jspb_value(raw)

    if (raw := rich.get(57)) is not None:
        plan = _as_message(raw)
        if plan is not None:
            payload = _message_to_jspb(plan)
            while len(payload) < 8:
                payload.append(None)
            if (url_raw := plan.get(1)) is not None:
                url_message = _as_message(url_raw)
                payload[0] = (
                    _message_to_jspb(url_message)
                    if url_message is not None
                    else _jspb_value(url_raw)
                )
            ensure_index(56)
            # read_chat exposes field 57 as a list of artifact entries while
            # the processSession proto carries a single entry message.
            result[56] = [payload]
        else:
            ensure_index(56)
            result[56] = _jspb_value(raw)

    return result


def _candidate_to_jspb(candidate_message: dict[int, Any]) -> list[Any]:
    rich_raw = candidate_message.get(13)
    rich = _as_message(rich_raw) if rich_raw is not None else None
    fields = candidate_message
    if rich is not None:
        # Field 13 is converted separately below; skip it in the generic pass
        # so large rich-content payloads are not parsed twice.
        fields = {number: value for number, value in candidate_message.items() if number != 13}
    candidate = _message_to_jspb(fields, _CANDIDATE_SCHEMA)
    if rich is not None:
        while len(candidate) <= 12:
            candidate.append(None)
        candidate[12] = _rich_content_to_jspb(rich)
    return candidate


def _force_message(value: Any, schema: dict[int, Any] | None = None) -> Any:
    """Convert a value known by schema to be a nested protobuf message."""
    if isinstance(value, list):
        return [_force_message(item, schema) for item in value]
    if isinstance(value, dict):
        return _message_to_jspb(value, schema)
    if isinstance(value, (bytes, bytearray)):
        try:
            nested = parse_message(bytes(value))
        except ValueError:
            return _jspb_value(value)
        return _message_to_jspb(nested, schema)
    return value


def _message_to_jspb(message: dict[int, Any], schema: dict[int, Any] | None = None) -> list[Any]:
    """Convert a parsed protobuf message into a JSPB-style array."""
    if not message:
        return []
    result: list[Any] = [None] * max(message)
    for field, value in message.items():
        if field < 1:
            continue
        nested_schema = schema.get(field) if schema else None
        if nested_schema is not None:
            result[field - 1] = _force_message(value, nested_schema)
        else:
            result[field - 1] = _jspb_value(value)
    return result


def _jspb_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_jspb_value(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if not raw:
            return ""
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        if text and (text.isprintable() or text.translate(_PRINTABLE_WS_TRANSLATE).isprintable()):
            return text
        try:
            return _message_to_jspb(parse_message(raw))
        except ValueError:
            return raw
    return value


def _find_tokens(value: str, prefix: str) -> Iterable[str]:
    """Yield identifier-like tokens with the given prefix from a string."""
    start = 0
    while True:
        index = value.find(prefix, start)
        if index == -1:
            return
        if index > 0 and (value[index - 1].isalnum() or value[index - 1] in "_-"):
            start = index + 1
            continue
        end = index + len(prefix)
        while end < len(value) and (value[end].isalnum() or value[end] in "_-"):
            end += 1
        if end > index + len(prefix):
            yield value[index:end]
        start = end if end > index else index + 1
