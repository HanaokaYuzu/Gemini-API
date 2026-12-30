import time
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
    RemySchedule,
    RPCData,
    TaskGoal,
    TaskProgress,
)
from gemini_webapi.types.notebook import Notebook, normalize_notebook_id, notebook_resource
from gemini_webapi.utils import (
    extract_deep_research_document,
    extract_deep_research_plan,
    extract_generated_image_id,
    get_nested_value,
    get_rich_content_field,
    logger,
)
from gemini_webapi.utils.error_handling import (
    format_rpc_error_detail,
    get_batchexecute_error,
    rpc_error_detail,
)
from gemini_webapi.utils.urls import authuser_app_path, with_authuser_path

if TYPE_CHECKING:
    from curl_cffi.requests import Response


def _parse_chat_info(chat_data: Any) -> ChatInfo | None:
    """Parse a chat item into :class:`ChatInfo`."""

    if not (isinstance(chat_data, list) and len(chat_data) > 1):
        return None
    cid = get_nested_value(chat_data, [0], "")
    if not isinstance(cid, str) or not cid:
        return None
    title = get_nested_value(chat_data, [1], "")
    if not isinstance(title, str):
        title = ""
    is_pinned = bool(get_nested_value(chat_data, [2]))
    timestamp_data = get_nested_value(chat_data, [5])
    timestamp = 0.0
    if isinstance(timestamp_data, list) and len(timestamp_data) >= 2:
        try:
            timestamp = float(timestamp_data[0]) + (float(timestamp_data[1]) / 1e9)
        except (TypeError, ValueError):
            timestamp = 0.0
    notebook = normalize_notebook_id(get_nested_value(chat_data, [7]))
    return ChatInfo(
        cid=cid,
        title=title,
        is_pinned=is_pinned,
        timestamp=timestamp,
        notebook=notebook,
    )


def _collect_image_metadata(node: Any) -> list[list[Any]]:
    """Find rich generated-image metadata entries in a turn wrapper."""
    found: list[list[Any]] = []
    if not isinstance(node, list):
        return found
    if (
        len(node) >= 10
        and isinstance(node[1], (list, str))
        and node[1]
        and isinstance(node[3], list)
        and bool(node[3])
    ):
        found.append(node)
    for item in node:
        if isinstance(item, list):
            found.extend(_collect_image_metadata(item))
    return found


def _enrich_generated_images(generated_images: list[Any], conv_turn: Any) -> None:
    """Attach full image metadata (description/token) from the turn wrapper."""
    entries = _collect_image_metadata(get_nested_value(conv_turn, [3, 12]))
    if not entries:
        return
    by_id: dict[str, list[Any]] = {}
    for entry in entries:
        if image_id := extract_generated_image_id(get_nested_value(entry, [1])):
            by_id[image_id] = entry
    for image in generated_images:
        image_id = getattr(image, "image_id", "")
        if entry := by_id.get(image_id):
            image.raw_generation_data = entry
            description = get_nested_value(entry, [1, 2]) or get_nested_value(entry, [3, 1])
            if isinstance(description, str) and description:
                image.alt = description


class ChatMixin:
    """Mixin class providing chat management functionality for GeminiClient.

    Handles fetching, listing, reading, and deleting chats via server RPCs.
    """

    if TYPE_CHECKING:
        # Provided by GeminiClient, which composes this mixin
        timezone: str
        authuser: int

        async def _batch_execute(
            self,
            payloads: list[RPCData],
            source_path: str | None = None,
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
        self._recent_chats_next_page_token: str | None = None
        self._recent_chats_seen_page_tokens: set[str] = set()
        self._notebook_chat_caches: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _parse_chat_list(part_body: Any) -> tuple[list[ChatInfo], str | None]:
        """Parse one MaZiqc response body into chats plus its continuation token."""
        next_page_token = get_nested_value(part_body, [1])
        if not isinstance(next_page_token, str) or not next_page_token:
            next_page_token = None

        chats: list[ChatInfo] = []
        chat_list = get_nested_value(part_body, [2])
        if isinstance(chat_list, list):
            seen: set[str] = set()
            for chat_data in chat_list:
                chat = _parse_chat_info(chat_data)
                if chat is None or chat.cid in seen:
                    continue
                seen.add(chat.cid)
                chats.append(chat)
        return chats, next_page_token

    def _chat_source_path(self, notebook: Notebook | str | None = None) -> str:
        """Return the account-scoped page path for chat list requests."""
        if notebook is not None:
            if notebook_id := normalize_notebook_id(notebook):
                return with_authuser_path(f"/notebook/{notebook_id}", self.authuser)
            raise ValueError("A valid notebook id is required.")
        return authuser_app_path(self.authuser)

    async def _fetch_chat_page(
        self,
        page_size: int,
        page_token: str | None = None,
        *,
        notebook: Notebook | str | None = None,
    ) -> tuple[list[ChatInfo], str | None]:
        """Fetch one page of conversations using the live MaZiqc pagination payload."""
        resource = notebook_resource(notebook) if notebook is not None else None
        if notebook is not None and not resource:
            raise ValueError("A valid notebook id is required.")
        chat_filter: list[Any] = (
            [None, None, 1, resource, 1]
            if resource
            else [None, None, 1, None, None, None, None, None, None, 1]
        )
        response_chats = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.LIST_CONVERSATIONS,
                    payload=msgspec.json.encode([page_size, page_token, chat_filter]).decode(
                        "utf-8"
                    ),
                ),
            ],
            source_path=self._chat_source_path(notebook),
        )

        chats_json = self._parse_rpc_results(response_chats.text, GRPC.LIST_CONVERSATIONS)
        chats: list[ChatInfo] = []
        next_page_token: str | None = None
        seen: set[str] = set()
        for part_body in chats_json:
            page_chats, page_token = self._parse_chat_list(part_body)
            if page_token is not None:
                next_page_token = page_token
            for chat in page_chats:
                if chat.cid not in seen:
                    seen.add(chat.cid)
                    chats.append(chat)
            if isinstance(get_nested_value(part_body, [2]), list):
                break
        return chats, next_page_token

    async def _fetch_recent_chats(
        self, recent: int = 26, *, notebook: Notebook | str | None = None
    ) -> None:
        """Fetch the initial (newest) page of chats and retain its continuation token.

        The default page size follows the sidebar formula for a typical desktop
        viewport: ``clamp(ceil(innerHeight / 36) + 5, 13, 60)``.
        """
        if not self._check_account_status():
            return

        chats, next_page_token = await self._fetch_chat_page(recent, None, notebook=notebook)
        if notebook is not None:
            resource = notebook_resource(notebook)
            if not resource:
                raise ValueError("A valid notebook id is required.")
            self._notebook_chat_caches[resource] = {
                "chats": chats,
                "next_page_token": next_page_token,
                "seen_page_tokens": set(),
            }
            return
        self._recent_chats = chats
        self._recent_chats_next_page_token = next_page_token
        self._recent_chats_seen_page_tokens = set()

    def _get_chat_scope(
        self, notebook: Notebook | str | None
    ) -> tuple[list[ChatInfo] | None, str | None, set[str]]:
        if notebook is None:
            return (
                self._recent_chats,
                self._recent_chats_next_page_token,
                self._recent_chats_seen_page_tokens,
            )
        resource = notebook_resource(notebook)
        if not resource:
            raise ValueError("A valid notebook id is required.")
        state = self._notebook_chat_caches.get(resource)
        if state is None:
            return None, None, set()
        return state["chats"], state["next_page_token"], state["seen_page_tokens"]

    def _set_chat_scope_token(self, notebook: Notebook | str | None, token: str | None) -> None:
        if notebook is None:
            self._recent_chats_next_page_token = token
            return
        resource = notebook_resource(notebook)
        if resource and resource in self._notebook_chat_caches:
            self._notebook_chat_caches[resource]["next_page_token"] = token

    async def fetch_more_chats(
        self, page_size: int = 20, *, notebook: Notebook | str | None = None
    ) -> list[ChatInfo]:
        """Fetch the next page of older chats, mirroring sidebar infinite scroll.

        Live web requests 20 conversations per older page with the continuation token
        returned by the previous ``MaZiqc`` response.

        Parameters
        ----------
        page_size: `int`, optional
            Number of chats to request for this older page, by default 20.

        Returns
        -------
        `list[gemini_webapi.types.ChatInfo]`
            Newly loaded chats appended to the cache. Empty when there are no more
            pages (or when the client has no initialized chat cache).

        """
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if not self._check_account_status():
            logger.warning("[list_chats] Account is unavailable; cannot load older chats.")
            return []
        chats, token, seen_tokens = self._get_chat_scope(notebook)
        if chats is None:
            return []
        if not token:
            return []
        if token in seen_tokens:
            logger.warning("[list_chats] Continuation token cycle detected; stopping pagination.")
            self._set_chat_scope_token(notebook, None)
            return []

        page_chats, next_page_token = await self._fetch_chat_page(
            page_size, token, notebook=notebook
        )
        seen_tokens.add(token)
        if next_page_token in seen_tokens:
            logger.warning("[list_chats] Continuation token cycle detected; stopping pagination.")
            next_page_token = None

        seen = {chat.cid for chat in chats}
        added = [chat for chat in page_chats if chat.cid not in seen]
        chats.extend(added)
        self._set_chat_scope_token(notebook, next_page_token)
        return added

    def _remember_chat_turn(
        self,
        cid: str,
        prompt: str,
        *,
        timestamp: float | None = None,
        title: str | None = None,
        notebook: Notebook | str | None = None,
        notebook_known: bool = True,
    ) -> None:
        """Refresh cached conversation lists after a successful turn."""
        if not cid:
            return
        normalized_notebook = normalize_notebook_id(notebook)
        notebook_changed = notebook is not None or notebook_known
        if notebook is not None and normalized_notebook is None:
            return
        now = time.time() if timestamp is None else timestamp

        if self._recent_chats is not None:
            for index, chat in enumerate(self._recent_chats):
                if chat.cid == cid:
                    updates: dict[str, Any] = {"timestamp": max(chat.timestamp, now)}
                    if title:
                        updates["title"] = title
                    if notebook_changed:
                        updates["notebook"] = normalized_notebook
                    self._recent_chats[index] = chat.model_copy(update=updates)
                    break
            else:
                self._recent_chats.append(
                    ChatInfo(
                        cid=cid,
                        title=title or prompt[:128],
                        is_pinned=False,
                        timestamp=now,
                        notebook=normalized_notebook,
                    )
                )
            self._recent_chats.sort(key=lambda chat: (not chat.is_pinned, -chat.timestamp))

        if normalized_notebook is not None:
            resource = notebook_resource(normalized_notebook)
            state = self._notebook_chat_caches.get(resource) if resource else None
            if state is not None:
                chats: list[ChatInfo] = state["chats"]
                for index, chat in enumerate(chats):
                    if chat.cid == cid:
                        updates = {
                            "timestamp": max(chat.timestamp, now),
                            "notebook": normalized_notebook,
                        }
                        if title:
                            updates["title"] = title
                        chats[index] = chat.model_copy(update=updates)
                        break
                else:
                    chats.append(
                        ChatInfo(
                            cid=cid,
                            title=title or prompt[:128],
                            is_pinned=False,
                            timestamp=now,
                            notebook=normalized_notebook,
                        )
                    )
                chats.sort(key=lambda chat: (not chat.is_pinned, -chat.timestamp))
        elif notebook_changed:
            for state in self._notebook_chat_caches.values():
                state["chats"][:] = [chat for chat in state["chats"] if chat.cid != cid]

    def _cache_chat_notebook_change(
        self,
        cid: str,
        notebook: Notebook | str | None,
        chat_info: ChatInfo | None = None,
    ) -> None:
        """Update in-memory caches after attach/detach of an existing chat."""

        normalized_notebook = normalize_notebook_id(notebook)
        resource = notebook_resource(normalized_notebook) if normalized_notebook else None
        if self._recent_chats is not None:
            for index, chat in enumerate(self._recent_chats):
                if chat.cid != cid:
                    continue
                updates: dict[str, Any] = {"notebook": normalized_notebook}
                if chat_info is not None:
                    updates["title"] = chat_info.title
                    updates["timestamp"] = chat_info.timestamp
                    updates["is_pinned"] = chat_info.is_pinned
                self._recent_chats[index] = chat.model_copy(update=updates)
                break
            self._recent_chats.sort(key=lambda chat: (not chat.is_pinned, -chat.timestamp))

        target_state = self._notebook_chat_caches.get(resource) if resource else None
        for key, state in self._notebook_chat_caches.items():
            if key != resource:
                state["chats"][:] = [chat for chat in state["chats"] if chat.cid != cid]
        if target_state is not None:
            chats = target_state["chats"]
            for index, chat in enumerate(chats):
                if chat.cid != cid:
                    continue
                updates = {"notebook": normalized_notebook}
                if chat_info is not None:
                    updates.update(
                        {
                            "title": chat_info.title,
                            "timestamp": chat_info.timestamp,
                            "is_pinned": chat_info.is_pinned,
                        }
                    )
                chats[index] = chat.model_copy(update=updates)
                break
            else:
                if chat_info is not None:
                    chats.append(chat_info.model_copy(update={"notebook": normalized_notebook}))
                    chats.sort(key=lambda item: (not item.is_pinned, -item.timestamp))

    def _forget_notebook_cache(self, notebook: Notebook | str | None) -> None:
        """Drop cached chats belonging to a deleted Notebook."""

        notebook_id = normalize_notebook_id(notebook)
        resource = notebook_resource(notebook_id) if notebook_id else None
        if resource:
            self._notebook_chat_caches.pop(resource, None)
        if notebook_id:
            for state in self._notebook_chat_caches.values():
                state["chats"][:] = [
                    chat for chat in state["chats"] if chat.notebook != notebook_id
                ]
            if self._recent_chats is not None:
                self._recent_chats[:] = [
                    chat for chat in self._recent_chats if chat.notebook != notebook_id
                ]

    async def fetch_all_chats(
        self,
        *,
        refresh: bool = False,
        page_size: int = 20,
        notebook: Notebook | str | None = None,
    ) -> list[ChatInfo] | None:
        """Explicitly load every remaining older page of chat history.

        Equivalent to scrolling the live web sidebar all the way to the bottom.
        Prefer ``list_chats()`` / ``fetch_more_chats()`` when mirroring lazy loading.

        Parameters
        ----------
        refresh: `bool`, optional
            Reload the newest page from Gemini before loading older pages.
        page_size: `int`, optional
            Number of chats requested per older page, by default 20.
        notebook: `str | Notebook`, optional
            Restrict to chats inside this Notebook.

        Returns
        -------
        `list[gemini_webapi.types.ChatInfo] | None`
            Every loaded conversation, or `None` if the client holds no session cache.

        """
        if page_size <= 0:
            raise ValueError("page_size must be positive")

        if refresh:
            if not self._check_account_status():
                return None
            await self._fetch_recent_chats(notebook=notebook)
        if notebook is not None:
            resource = notebook_resource(notebook)
            if not resource:
                raise ValueError("A valid notebook id is required.")
            if resource not in self._notebook_chat_caches:
                if not self._check_account_status():
                    return None
                await self._fetch_recent_chats(notebook=notebook)
        chats, _, _ = self._get_chat_scope(notebook)
        if chats is None:
            return None

        while True:
            _, token, _ = self._get_chat_scope(notebook)
            if not token:
                break
            await self.fetch_more_chats(page_size=page_size, notebook=notebook)
            _, next_token, _ = self._get_chat_scope(notebook)
            if next_token == token:
                break
        return list(chats)

    async def list_chats(
        self,
        limit: int | None = None,
        *,
        refresh: bool = False,
        page_size: int = 20,
        notebook: Notebook | str | None = None,
    ) -> list[ChatInfo] | None:
        """List currently loaded conversations, optionally loading up to a limit.

        By default this behaves like the live web sidebar before scrolling: it returns
        the pages already cached (the initial page after client init, plus any pages
        loaded through ``fetch_more_chats``) without fetching every older page. Pass
        ``limit`` to lazily load older pages until that many chats are available, or
        call ``fetch_all_chats`` to explicitly scroll to the end of history.

        Parameters
        ----------
        limit: `int`, optional
            Maximum number of chats to return. When provided, older pages are loaded
            until at least ``limit`` chats are cached or history is exhausted. When
            omitted, only currently loaded pages are returned without extra requests.
        refresh: `bool`, optional
            Reload the newest page from Gemini before returning, replacing the cached
            page chain. Useful after generating content with this client or when
            conversations were added or changed elsewhere.
        page_size: `int`, optional
            Number of chats requested per older page, by default 20 (live web value).
        notebook: `str | Notebook`, optional
            Restrict results to chats inside this Notebook.

        Returns
        -------
        `list[gemini_webapi.types.ChatInfo] | None`
            The list of conversations, or `None` if the client holds no session cache.

        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if page_size <= 0:
            raise ValueError("page_size must be positive")

        if refresh:
            if not self._check_account_status():
                return None
            await self._fetch_recent_chats(notebook=notebook)
        if notebook is not None:
            resource = notebook_resource(notebook)
            if not resource:
                raise ValueError("A valid notebook id is required.")
            if resource not in self._notebook_chat_caches:
                if not self._check_account_status():
                    return None
                await self._fetch_recent_chats(notebook=notebook)
        chats, _, _ = self._get_chat_scope(notebook)
        if chats is None:
            return None

        if limit is not None:
            while True:
                _, token, _ = self._get_chat_scope(notebook)
                if not token or len(chats) >= limit:
                    break
                await self.fetch_more_chats(page_size=page_size, notebook=notebook)
                _, next_token, _ = self._get_chat_scope(notebook)
                if next_token == token:
                    break
            return list(chats[:limit])

        return list(chats)

    async def get_chat_notebook(self, cid: str) -> str | None:
        """Return the Notebook UUID for a chat, or ``None``."""

        if not cid:
            return None
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.LIST_CONVERSATIONS,
                    payload=msgspec.json.encode([1, None, [None, None, 1, None, 1, cid]]).decode(
                        "utf-8"
                    ),
                ),
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_CONVERSATIONS))
        for part_body in bodies:
            chats, _ = self._parse_chat_list(part_body)
            for chat in chats:
                if chat.cid == cid:
                    return chat.notebook
        return None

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
                    # Turn-list payload: [chat_id, limit, next_page_token,
                    # request_source, theme, capabilities, unused, feature_flag].
                    payload=msgspec.json.encode(
                        [cid, limit, None, 1, [0], [4, 52, 12], None, 1]
                    ).decode("utf-8"),
                ),
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_CONVERSATION_TURNS))
        if not bodies:
            if detail := rpc_error_detail(response.text, GRPC.LIST_CONVERSATION_TURNS):
                raise APIError(f"Failed to read chat {cid!r}: {detail}", response=response)
            return None

        notebook: str | None = None
        for part_body in bodies:
            turns_data = get_nested_value(part_body, [0])
            if not turns_data:
                continue

            chat_turns = []
            for conv_turn in turns_data:
                if notebook is None:
                    notebook = normalize_notebook_id(get_nested_value(conv_turn, [7]))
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
                        # document while the task runs server-side. The extracted
                        # document distinguishes it from other card turns.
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
                            # Still generating / searching / thinking. Status 1 is
                            # in-progress even when rich content has no progress
                            # metadata yet.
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
                            follow_ups,
                            task_progress,
                        ) = self._parse_candidate(candidate_data, cid, rid, rcid)
                        _enrich_generated_images(generated_images, conv_turn)
                        plan_data = extract_deep_research_plan(candidate_data, fallback_text=text)
                        plan = (
                            DeepResearchPlan(**plan_data, metadata=[cid, rid], cid=cid)
                            if plan_data
                            else None
                        )
                        document = DeepResearchDocument(**doc_data) if doc_data else None
                        wrapper_progress = TaskProgress.from_events(
                            get_nested_value(conv_turn, [3, 4])
                        )
                        if wrapper_progress is not None:
                            task_progress = wrapper_progress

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
                                follow_ups=follow_ups,
                                deep_research_plan=plan,
                                deep_research_document=document,
                                task_progress=task_progress,
                                completion_status=(
                                    completion_status
                                    if isinstance(completion_status, int)
                                    and not isinstance(completion_status, bool)
                                    else None
                                ),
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

            return ChatHistory(cid=cid, turns=chat_turns, notebook=notebook)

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
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        if not list(self._parse_rpc_results(response.text, GRPC.DELETE_CONVERSATION)):
            detail = rpc_error_detail(response.text, GRPC.DELETE_CONVERSATION)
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

    async def get_goal(self, cid: str) -> TaskGoal | None:
        """Fetch the Tasks/Remy goal attached to a conversation."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_REMY_GOAL,
                    payload=msgspec.json.encode([cid]).decode("utf-8"),
                ),
            ]
        )
        try:
            bodies = list(self._parse_rpc_results(response.text, GRPC.GET_REMY_GOAL))
        except APIError:
            error = get_batchexecute_error(response.text, GRPC.GET_REMY_GOAL)
            if error is not None and error.is_not_found:
                return None
            raise
        if bodies:
            raw = bodies[0]
            if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
                raw = raw[0]
            return TaskGoal.from_rpc(raw)
        error = get_batchexecute_error(response.text, GRPC.GET_REMY_GOAL)
        if error is not None:
            if error.is_not_found:
                return None
            detail = format_rpc_error_detail(error)
            raise APIError(f"Failed to fetch goal for {cid!r}: {detail}", response=response)
        return None

    async def list_goals(self) -> list[TaskGoal]:
        """List Remy goals."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute([RPCData(rpcid=GRPC.LIST_GOALS, payload="[]")])
        goals: list[TaskGoal] = []
        for body in self._parse_rpc_results(response.text, GRPC.LIST_GOALS):
            if not isinstance(body, list):
                continue
            for item in body:
                goal = TaskGoal.from_rpc(item)
                if goal is not None:
                    goals.append(goal)
        return goals

    @staticmethod
    def _parse_remy_goal_list(bodies: list[Any]) -> list[TaskGoal]:
        goals: list[TaskGoal] = []

        def walk(node: Any, depth: int = 0) -> None:
            if depth > 3 or not isinstance(node, list) or not node:
                return
            if isinstance(node[0], str):
                goal = TaskGoal.from_rpc(node)
                if goal is not None:
                    goals.append(goal)
                return
            if all(isinstance(item, list) and item and isinstance(item[0], str) for item in node):
                for item in node:
                    goal = TaskGoal.from_rpc(item)
                    if goal is not None:
                        goals.append(goal)
                return
            for item in node:
                if isinstance(item, list):
                    walk(item, depth + 1)

        for body in bodies:
            walk(body)
        return goals

    async def list_remy_goals(self) -> list[TaskGoal]:
        """List Remy goals for Tasks conversations."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute([RPCData(rpcid=GRPC.LIST_REMY_GOALS, payload="[]")])
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_REMY_GOALS))
        return self._parse_remy_goal_list(bodies)

    async def search_remy_goals(self, query: str) -> list[TaskGoal]:
        """Search Remy goals by query string."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.SEARCH_REMY_GOALS,
                    payload=msgspec.json.encode([query]).decode("utf-8"),
                ),
            ]
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.SEARCH_REMY_GOALS))
        return self._parse_remy_goal_list(bodies)

    async def get_goal_details(self, cid: str) -> Any:
        """Fetch goal details for a conversation."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_GOAL_DETAILS,
                    payload=msgspec.json.encode([cid, None, None, 0]).decode("utf-8"),
                ),
            ]
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.GET_GOAL_DETAILS))
        return bodies[0] if bodies else None

    async def mark_tasks_as_read(self, cid: str) -> None:
        """Mark Tasks in a conversation as read (k81mDb)."""
        self._check_account_status(raise_error=True)
        await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.MARK_TASKS_AS_READ,
                    payload=msgspec.json.encode([cid]).decode("utf-8"),
                ),
            ]
        )

    async def list_remy_schedules(self) -> list[RemySchedule]:
        """List scheduled Tasks."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [RPCData(rpcid=GRPC.LIST_REMY_SCHEDULES, payload="[]")],
            source_path=with_authuser_path("/scheduled", self.authuser),
        )
        schedules: list[RemySchedule] = []
        for body in self._parse_rpc_results(response.text, GRPC.LIST_REMY_SCHEDULES):
            if not isinstance(body, list) or not body:
                continue
            raw_list = body[0]
            if not isinstance(raw_list, list):
                continue
            for item in raw_list:
                schedule = RemySchedule.from_rpc(item)
                if schedule is not None:
                    schedules.append(schedule)
        return schedules

    async def get_remy_schedule(self, schedule_id: str) -> RemySchedule | None:
        """Read one scheduled Task by id (Mfr55e)."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.READ_REMY_SCHEDULE,
                    payload=msgspec.json.encode([schedule_id]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/scheduled", self.authuser),
        )
        for body in self._parse_rpc_results(response.text, GRPC.READ_REMY_SCHEDULE):
            schedule = RemySchedule.from_rpc(body)
            if schedule is not None:
                return schedule
        return None

    async def create_remy_schedule(
        self,
        title: str,
        prompt: str,
        *,
        description: str = "",
        schedule_spec: Any = None,
        timezone: str | None = None,
        status: int = 1,
    ) -> RemySchedule | None:
        """Create a scheduled Task."""
        self._check_account_status(raise_error=True)
        schedule: list[Any] = [None] * 25
        schedule[0] = ""
        schedule[1] = title
        schedule[2] = None
        schedule[3] = schedule_spec if schedule_spec is not None else [[5]]
        schedule[6] = timezone or self.timezone
        schedule[7] = prompt
        schedule[8] = description
        schedule[9] = status
        schedule[24] = 1
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.CREATE_REMY_SCHEDULE,
                    payload=msgspec.json.encode([schedule]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/scheduled", self.authuser),
        )
        for body in self._parse_rpc_results(response.text, GRPC.CREATE_REMY_SCHEDULE):
            created = RemySchedule.from_rpc(body)
            if created is not None:
                return created
        return None

    async def update_remy_schedule(
        self, schedule: RemySchedule, **changes: Any
    ) -> RemySchedule | None:
        """Update a scheduled Task; also used for pause/resume."""
        self._check_account_status(raise_error=True)
        payload = schedule.update_payload(**changes)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.UPDATE_REMY_SCHEDULE,
                    payload=msgspec.json.encode([payload]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/scheduled", self.authuser),
        )
        for body in self._parse_rpc_results(response.text, GRPC.UPDATE_REMY_SCHEDULE):
            updated = RemySchedule.from_rpc(body)
            if updated is not None:
                return updated
        return None

    async def pause_remy_schedule(self, schedule: RemySchedule) -> RemySchedule | None:
        """Pause a scheduled Task."""
        return await self.update_remy_schedule(schedule, status=2, enabled=False)

    async def resume_remy_schedule(self, schedule: RemySchedule) -> RemySchedule | None:
        """Resume a paused scheduled Task."""
        return await self.update_remy_schedule(schedule, status=1, enabled=True)

    async def delete_remy_schedule(self, schedule_id: str) -> None:
        """Delete a scheduled Task."""
        self._check_account_status(raise_error=True)
        await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.DELETE_REMY_SCHEDULE,
                    payload=msgspec.json.encode([schedule_id]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/scheduled", self.authuser),
        )
