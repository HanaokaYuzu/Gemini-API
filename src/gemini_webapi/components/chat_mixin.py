from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import msgspec

from gemini_webapi.constants import GRPC, Field
from gemini_webapi.exceptions import APIError
from gemini_webapi.types import (
    Candidate,
    ChatHistory,
    ChatInfo,
    ChatTurn,
    DeepResearchDocument,
    DeepResearchPlan,
    ModelOutput,
    RPCData,
)
from gemini_webapi.utils import (
    extract_deep_research_document,
    extract_deep_research_plan,
    extract_json_from_response,
    get_nested_value,
    get_rich_content_field,
    logger,
)

if TYPE_CHECKING:
    from curl_cffi.requests import Response


def _rpc_error_detail(response_text: str, target_id: str) -> str | None:
    """Extract the server-side error message for a failed batchexecute RPC part."""
    try:
        parts = extract_json_from_response(response_text)
    except Exception:
        return None
    for part in parts:
        if get_nested_value(part, [1]) != target_id:
            continue
        code = get_nested_value(part, [5, 2, 0, 1, 0])
        message = get_nested_value(part, [5, 2, 0, 1, 2])
        if code is None:
            code = get_nested_value(part, [5, 0])
        if code is None and not message:
            continue
        if isinstance(message, str) and message:
            detail = message
        elif code == 7:
            detail = "Permission denied or unauthenticated."
        else:
            detail = "Unknown RPC error"
        if code is not None and str(code) not in detail:
            detail += f" (code {code})"
        return detail
    return None


class ChatMixin:
    """Mixin class providing chat management functionality for GeminiClient.

    Handles fetching, listing, reading, and deleting chats via server RPCs.
    """

    if TYPE_CHECKING:
        # Provided by GeminiClient, which composes this mixin
        async def _batch_execute(
            self,
            payloads: list[RPCData],
            source_path: str = "/app",
            close_on_error: bool = True,
            **kwargs,
        ) -> "Response": ...

        def _check_account_status(self, raise_error: bool = False) -> bool: ...

        def _parse_candidate(
            self, candidate_data: list[Any], cid: str, rid: str, rcid: str
        ) -> tuple[Any, ...]: ...

        def _parse_rpc_results(self, response_text: str, target_id: str) -> Any: ...

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recent_chats: list[ChatInfo] | None = None

    async def _fetch_recent_chats(self, recent: int = 26) -> None:
        """Fetch and parse recent chats using the live web payload.

        The live sidebar derives its initial page size from the viewport height:
        ``clamp(ceil(innerHeight / 36) + 5, 13, 60)``. 26 matches the current
        desktop capture (innerHeight=729px -> ceil(729/36) + 5 = 26).
        """
        if not self._check_account_status():
            return

        recent_chats: list[ChatInfo] = []

        response_chats = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.LIST_CONVERSATIONS,
                    payload=msgspec.json.encode(
                        [recent, None, [None, None, 1, None, None, None, None, None, None, 1]]
                    ).decode("utf-8"),
                ),
            ]
        )

        chats_json = self._parse_rpc_results(response_chats.text, GRPC.LIST_CONVERSATIONS)
        for part_body in chats_json:
            chat_list = get_nested_value(part_body, [2])
            if isinstance(chat_list, list):
                for chat_data in chat_list:
                    if isinstance(chat_data, list) and len(chat_data) > 1:
                        cid = get_nested_value(chat_data, [0], "")
                        title = get_nested_value(chat_data, [1], "")
                        is_pinned = bool(get_nested_value(chat_data, [2]))
                        timestamp_data = get_nested_value(chat_data, [5])
                        timestamp = 0.0
                        if isinstance(timestamp_data, list) and len(timestamp_data) >= 2:
                            seconds = timestamp_data[0]
                            nanos = timestamp_data[1]
                            timestamp = float(seconds) + (float(nanos) / 1e9)

                        if cid and all(c.cid != cid for c in recent_chats):
                            recent_chats.append(
                                ChatInfo(
                                    cid=cid,
                                    title=title,
                                    is_pinned=is_pinned,
                                    timestamp=timestamp,
                                )
                            )
                break

        self._recent_chats = recent_chats

    def list_chats(self) -> list[ChatInfo] | None:
        """List all conversations.

        Returns
        -------
        `list[gemini_webapi.types.ChatInfo] | None`
            The list of conversations. Returns `None` if the client holds no session cache.

        """
        return self._recent_chats

    async def read_chat(self, cid: str, limit: int = 10) -> ChatHistory | None:
        """Fetch the complete conversation history by chat ID, ordered from the latest turn to the oldest.

        Parameters
        ----------
        cid: `str`
            The ID of the chat to read (e.g. "c_...").
        limit: `int`, optional
            The maximum number of turns to fetch, by default 10.

        Returns
        -------
        :class:`ChatHistory` | None
            The conversation history, or None while the response is still being generated
            or the chat has no turns.

        Raises
        ------
        `APIError`
            If Gemini rejects the request or the RPC returns an error.

        """
        self._check_account_status(raise_error=True)

        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.LIST_CONVERSATION_TURNS,
                    # Live hNvQHb payload: [cid, page_size, next_page_token,
                    # request_source=1, H1c{1: is_dark_theme=false},
                    # client_capabilities=[4,12], unused, feature_flag=1].
                    payload=msgspec.json.encode(
                        [cid, limit, None, 1, [0], [4, 12], None, 1]
                    ).decode("utf-8"),
                ),
            ]
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_CONVERSATION_TURNS))
        if not bodies:
            if detail := _rpc_error_detail(response.text, GRPC.LIST_CONVERSATION_TURNS):
                raise APIError(f"Failed to read chat {cid!r}: {detail}", response=response)
            return None

        for part_body in bodies:
            turns_data = get_nested_value(part_body, [0])
            if not turns_data:
                continue

            chat_turns = []
            for conv_turn in turns_data:
                rid = get_nested_value(conv_turn, [0, 1], "")
                turn_model_id = get_nested_value(conv_turn, [2, 4], "") or None

                if candidates_list := get_nested_value(conv_turn, [3, 0]):
                    output_candidates = []
                    for candidate_data in candidates_list:
                        completion_status = get_nested_value(candidate_data, [8, 0])
                        has_progress_signal = (
                            get_nested_value(
                                get_rich_content_field(candidate_data, Field.PROGRESS), [0]
                            )
                            is not None
                        )
                        doc_data = extract_deep_research_document(candidate_data)
                        # An accepted research turn reports status 1 with an empty
                        # document: the task is running server-side, a normal state
                        # rather than an interruption. The extracted document is the
                        # test, not the raw `[30][0]` slot a YouTube card also fills.
                        research_running = completion_status == 1 and doc_data is not None

                        if completion_status == 2:
                            # Finished successfully
                            logger.debug(
                                f"[read_chat] Gemini has successfully finalized the response for {cid!r}."
                            )
                        elif research_running:
                            logger.debug(
                                f"[read_chat] Deep research is running server-side for {cid!r}. "
                                "The report will attach to this turn once it completes."
                            )
                        elif completion_status == 1 or has_progress_signal:
                            # Still generating / searching / thinking. Status 1 is the
                            # live in-progress completion state even when the rich
                            # content carries no progress field yet.
                            logger.debug(
                                f"[read_chat] Gemini is still working on the response for {cid!r}. Continuing to wait..."
                            )
                            return None
                        else:
                            # Stopped generating (e.g. usage limit, policy refusal)
                            reason = (
                                get_nested_value(candidate_data, [1, 0])
                                or "Gemini has stopped generating (this is usually due to a safety policy, content filter, or daily usage limit)."
                            )
                            logger.warning(
                                f"[read_chat] Gemini generation was interrupted/stopped for {cid!r}. Reason: {reason}"
                            )

                        rcid = get_nested_value(candidate_data, [0])
                        if not rcid:
                            continue
                        (
                            text,
                            thoughts,
                            web_images,
                            generated_images,
                            generated_videos,
                            generated_media,
                            citations,
                            canvas_artifacts,
                        ) = self._parse_candidate(candidate_data, cid, rid, rcid)
                        plan_data = extract_deep_research_plan(candidate_data, fallback_text=text)
                        plan = (
                            DeepResearchPlan(**plan_data, metadata=[cid, rid], cid=cid)
                            if plan_data
                            else None
                        )
                        document = DeepResearchDocument(**doc_data) if doc_data else None

                        output_candidates.append(
                            Candidate(
                                rcid=rcid,
                                text=text,
                                text_delta=text,
                                thoughts=thoughts,
                                thoughts_delta=thoughts,
                                web_images=web_images,
                                generated_images=generated_images,
                                generated_videos=generated_videos,
                                generated_media=generated_media,
                                canvas_artifacts=canvas_artifacts,
                                citations=citations,
                                deep_research_plan=plan,
                                deep_research_document=document,
                            )
                        )
                    if output_candidates:
                        model_output = ModelOutput(
                            metadata=[cid, rid],
                            candidates=output_candidates,
                        )
                        chat_turns.append(
                            ChatTurn(
                                role="model",
                                text=model_output.text,
                                model_output=model_output,
                                model_id=turn_model_id,
                            )
                        )

                if user_text := get_nested_value(conv_turn, [2, 0, 0], ""):
                    chat_turns.append(ChatTurn(role="user", text=user_text))

            return ChatHistory(cid=cid, turns=chat_turns)

        return None

    async def fetch_latest_chat_response(
        self,
        cid: str,
        limit: int = 5,
        match: Callable[[ModelOutput], bool] | None = None,
    ) -> ModelOutput | None:
        """Fetch the latest model response from a chat by its cid.

        ``read_chat`` returns turns newest-first, so the first model turn is the most recent
        response. Used by ``ResearchMixin`` for fallback recovery when a streaming request
        fails but the server may have already produced a response.

        Parameters
        ----------
        cid: `str`
            The chat ID to read (e.g. ``"c_..."``).
        limit: `int`, optional
            Maximum number of turns to read back through, by default 5.
        match: `Callable`, optional
            Accept only a model output this returns `True` for, searching back from the
            newest turn. When nothing matches the newest output is still returned, so the
            caller always gets the conversation's current state - re-apply the same test to
            tell the two cases apart. Deep research needs this: a repeated confirmation can
            answer with a plain summary while the report stays on an earlier turn.

        Returns
        -------
        :class:`ModelOutput` | None
            The matching model output, the latest one when nothing matches, or ``None`` if
            the chat has no model turns.

        """
        self._check_account_status(raise_error=True)

        try:
            history = await self.read_chat(cid, limit=limit)
            if not history or not history.turns:
                logger.debug(f"fetch_latest_chat_response({cid!r}): no turns")
                return None

            latest: ModelOutput | None = None
            for turn in history.turns:  # newest-first
                if turn.role != "model" or not turn.model_output:
                    continue

                if latest is None:
                    latest = turn.model_output
                    logger.debug(
                        f"fetch_latest_chat_response({cid!r}): "
                        f"found model turn with {len(turn.text)} chars"
                    )

                if match is None:
                    return latest
                if match(turn.model_output):
                    return turn.model_output

            if latest is None:
                logger.debug(f"fetch_latest_chat_response({cid!r}): no model turns")
            return latest
        except Exception as e:
            logger.debug(f"fetch_latest_chat_response({cid!r}) failed: {type(e).__name__}: {e}")
            return None

    async def delete_chat(self, cid: str) -> None:
        """Delete a specific conversation by chat id.

        Parameters
        ----------
        cid: `str`
            The ID of the chat requiring deletion (e.g. "c_...").

        """
        self._check_account_status(raise_error=True)

        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.DELETE_CONVERSATION,
                    payload=msgspec.json.encode([cid]).decode("utf-8"),
                ),
            ]
        )
        if not list(self._parse_rpc_results(response.text, GRPC.DELETE_CONVERSATION)):
            detail = _rpc_error_detail(response.text, GRPC.DELETE_CONVERSATION)
            message = f"Failed to delete chat {cid!r}"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)
        if self._recent_chats is not None:
            self._recent_chats = [chat for chat in self._recent_chats if chat.cid != cid]
        await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_TASKS_IN_CONVERSATION,
                    payload=msgspec.json.encode([cid, [1, None, 0, 1]]).decode("utf-8"),
                ),
            ]
        )
