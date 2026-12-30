"""Notebook management helpers for Gemini Web."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import msgspec

from gemini_webapi.components.chat_mixin import _parse_chat_info
from gemini_webapi.constants import GRPC
from gemini_webapi.exceptions import APIError
from gemini_webapi.types import ChatInfo, RPCData
from gemini_webapi.types.notebook import (
    Notebook,
    NotebookType,
    normalize_notebook_id,
    notebook_resource,
    parse_notebook_entry,
)
from gemini_webapi.utils import get_nested_value
from gemini_webapi.utils.error_handling import (
    format_rpc_error_detail,
    get_batchexecute_error,
    rpc_error_detail,
)
from gemini_webapi.utils.urls import authuser_app_path, with_authuser_path

if TYPE_CHECKING:
    from curl_cffi.requests import Response

    from gemini_webapi.client import ChatSession


def _extract_chat_item(body: Any) -> Any | None:
    """Return the chat payload from a conversation update response."""

    second = get_nested_value(body, [1])
    if not isinstance(second, list) or not second:
        return None
    if isinstance(second[0], str):
        return second
    if isinstance(second[0], list):
        return second[0]
    return None


def _notebook_entries(body: Any) -> list[Any]:
    """Extract Notebook entries from an API response."""

    if not isinstance(body, list) or not body:
        return []
    if isinstance(body[0], str) and body[0].startswith("notebooks/"):
        return [body]
    if (
        isinstance(body[0], list)
        and body[0]
        and isinstance(body[0][0], str)
        and body[0][0].startswith("notebooks/")
    ):
        # Get response wraps one entry: [[resource, obj, instructions, false]]
        return body
    # List response is [null, next_token, [entries...], [types...]]
    if len(body) > 2 and isinstance(body[2], list):
        return body[2]
    return []


class NotebookMixin:
    """Mixin class providing Notebook management for GeminiClient."""

    if TYPE_CHECKING:
        language: str
        authuser: int

        async def _batch_execute(
            self,
            payloads: list[RPCData],
            source_path: str | None = None,
            close_on_error: bool = True,
            **kwargs,
        ) -> Response: ...

        def _check_account_status(self, raise_error: bool = False) -> bool: ...

        def _parse_rpc_results(self, response_text: str, target_id: str) -> Any: ...

        def _cache_chat_notebook_change(
            self,
            cid: str,
            notebook: Notebook | str | None,
            chat_info: ChatInfo | None = None,
        ) -> None: ...

        def _forget_notebook_cache(self, notebook: Notebook | str | None) -> None: ...

    async def list_notebooks(self) -> list[Notebook]:
        """List all notebooks in the account."""

        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.LIST_NOTEBOOKS,
                    payload=msgspec.json.encode([2, [self.language], 0, None, [2]]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/notebooks/create", self.authuser),
        )
        notebooks: list[Notebook] = []
        seen: set[str] = set()
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_NOTEBOOKS))
        for body in bodies:
            for entry in _notebook_entries(body):
                notebook = parse_notebook_entry(entry)
                if notebook is not None and notebook.id not in seen:
                    seen.add(notebook.id)
                    notebooks.append(notebook)
        if not bodies:
            detail = rpc_error_detail(response.text, GRPC.LIST_NOTEBOOKS)
            message = "Failed to list notebooks"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)
        return notebooks

    async def get_notebook(self, notebook: Notebook | str) -> Notebook | None:
        """Get a Notebook by object, UUID, resource name, or URL."""

        self._check_account_status(raise_error=True)
        notebook_id = normalize_notebook_id(notebook)
        resource = notebook_resource(notebook_id)
        if not notebook_id or not resource:
            raise ValueError("A valid notebook id is required.")

        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.GET_NOTEBOOK,
                    payload=msgspec.json.encode([resource, [self.language], 0]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path(f"/notebook/{notebook_id}", self.authuser),
        )
        try:
            bodies = list(self._parse_rpc_results(response.text, GRPC.GET_NOTEBOOK))
        except APIError:
            error = get_batchexecute_error(response.text, GRPC.GET_NOTEBOOK)
            if error is not None and error.is_not_found:
                return None
            raise
        for body in bodies:
            for entry in _notebook_entries(body):
                parsed = parse_notebook_entry(entry)
                if parsed is not None:
                    return parsed
        error = get_batchexecute_error(response.text, GRPC.GET_NOTEBOOK)
        if error is not None:
            if error.is_not_found:
                return None
            detail = format_rpc_error_detail(error)
            raise APIError(f"Failed to fetch notebook {notebook_id!r}: {detail}", response=response)
        return None

    async def create_notebook(
        self,
        title: str,
        *,
        type: NotebookType | int = NotebookType.ORGANIZE,
    ) -> Notebook:
        """Create a Notebook with a title and optional mode."""

        self._check_account_status(raise_error=True)
        title = (title or "").strip()
        if not title:
            raise ValueError("Notebook title cannot be empty.")
        if len(title) > 500:
            raise ValueError("Notebook title cannot exceed 500 characters.")
        try:
            notebook_type = type if isinstance(type, NotebookType) else NotebookType(int(type))
        except (TypeError, ValueError) as exc:
            raise ValueError("Notebook type must be 1 (organize) or 3 (study).") from exc

        payload = [
            [
                title,
                "",
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                1,
                None,
                None,
                None,
                None,
                None,
                [2, None, None, None, int(notebook_type)],
            ]
        ]
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.CREATE_NOTEBOOK,
                    payload=msgspec.json.encode(payload).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path("/notebooks/create", self.authuser),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.CREATE_NOTEBOOK))
        notebook_id: str | None = None
        for body in bodies:
            if isinstance(body, list) and body:
                candidate = normalize_notebook_id(body[0])
                if candidate and (len(body) < 2 or bool(body[1])):
                    notebook_id = candidate
                    break
        if not notebook_id:
            detail = rpc_error_detail(response.text, GRPC.CREATE_NOTEBOOK)
            message = "Failed to create notebook"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)

        created = await self.get_notebook(notebook_id)
        if created is not None:
            return created
        return Notebook(id=notebook_id, title=title, type=notebook_type)

    async def update_notebook(
        self,
        notebook: Notebook | str,
        *,
        title: str | None = None,
        instructions: str | None = None,
        memory_enabled: bool | None = None,
        emoji: str | None = None,
    ) -> Notebook:
        """Update Notebook settings, preserving unspecified values."""

        self._check_account_status(raise_error=True)
        notebook_id = normalize_notebook_id(notebook)
        resource = notebook_resource(notebook_id)
        if not notebook_id or not resource:
            raise ValueError("A valid notebook id is required.")

        current = await self.get_notebook(notebook_id)
        if current is None:
            raise APIError(f"Notebook {notebook_id!r} was not found.")

        new_title = current.title if title is None else (title or "").strip()
        if not new_title:
            raise ValueError("Notebook title cannot be empty.")
        if len(new_title) > 500:
            raise ValueError("Notebook title cannot exceed 500 characters.")
        new_instructions = current.instructions if instructions is None else str(instructions)
        new_memory = current.memory_enabled if memory_enabled is None else bool(memory_enabled)
        new_emoji = current.emoji if emoji is None else (emoji or "📖")

        update_obj = [
            new_title,
            current.description,
            new_instructions,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            None,
            None,
            [None, None, 0, 1, 0],
            None,
            None,
            0,
            [2, None, None, None, int(current.type)],
            None,
            [new_emoji, None, None, None, None, None, 1 if new_memory else 0],
        ]
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.UPDATE_NOTEBOOK,
                    payload=msgspec.json.encode([resource, update_obj]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path(f"/notebook/{notebook_id}", self.authuser),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.UPDATE_NOTEBOOK))
        if not any(isinstance(body, list) and body and bool(body[0]) for body in bodies):
            detail = rpc_error_detail(response.text, GRPC.UPDATE_NOTEBOOK)
            message = f"Failed to update notebook {notebook_id!r}"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)

        refreshed = await self.get_notebook(notebook_id)
        if refreshed is not None:
            return refreshed
        return current.model_copy(
            update={
                "title": new_title,
                "instructions": new_instructions,
                "memory_enabled": new_memory,
                "emoji": new_emoji,
            }
        )

    async def delete_notebook(self, notebook: Notebook | str) -> None:
        """Delete a Notebook and all chats/sources it contains."""

        self._check_account_status(raise_error=True)
        notebook_id = normalize_notebook_id(notebook)
        resource = notebook_resource(notebook_id)
        if not notebook_id or not resource:
            raise ValueError("A valid notebook id is required.")

        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.DELETE_NOTEBOOK,
                    payload=msgspec.json.encode([resource]).decode("utf-8"),
                ),
            ],
            source_path=with_authuser_path(f"/notebook/{notebook_id}", self.authuser),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.DELETE_NOTEBOOK))
        succeeded = any(
            isinstance(body, list) and (len(body) == 0 or (len(body) == 1 and body[0] is True))
            for body in bodies
        )
        if not succeeded:
            detail = rpc_error_detail(response.text, GRPC.DELETE_NOTEBOOK)
            message = f"Failed to delete notebook {notebook_id!r}"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)
        self._forget_notebook_cache(notebook_id)

    async def attach_chat_to_notebook(
        self,
        chat: ChatSession | str,
        notebook: Notebook | str,
    ) -> ChatInfo | None:
        """Move a chat into a Notebook and return its updated info."""

        from gemini_webapi.client import ChatSession

        self._check_account_status(raise_error=True)
        cid = chat.cid if isinstance(chat, ChatSession) else str(chat or "")
        if not cid:
            raise ValueError("A chat session or chat id is required.")
        resource = notebook_resource(notebook)
        if not resource:
            raise ValueError("A valid notebook id is required.")

        payload = [
            None,
            [["bot_id", "bot_project_metadata"]],
            [
                cid,
                None,
                None,
                None,
                None,
                None,
                None,
                resource,
                None,
                None,
                None,
                None,
                None,
                [2],
            ],
        ]
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.UPDATE_CONVERSATION,
                    payload=msgspec.json.encode(payload).decode("utf-8"),
                ),
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.UPDATE_CONVERSATION))
        chat_info = None
        for body in bodies:
            chat_item = _extract_chat_item(body)
            if chat_item is not None:
                chat_info = _parse_chat_info(chat_item)
                if chat_info is not None:
                    break
        if chat_info is None:
            detail = rpc_error_detail(response.text, GRPC.UPDATE_CONVERSATION)
            message = f"Failed to move chat {cid!r} into notebook {resource!r}"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)

        target_notebook = chat_info.notebook or normalize_notebook_id(notebook)
        self._cache_chat_notebook_change(cid, target_notebook, chat_info)
        if isinstance(chat, ChatSession):
            chat.notebook = target_notebook
            chat._notebook_checked = True
        return chat_info

    async def move_chat_to_notebook(
        self,
        chat: ChatSession | str,
        notebook: Notebook | str,
    ) -> ChatInfo | None:
        """Alias for :meth:`attach_chat_to_notebook`."""

        return await self.attach_chat_to_notebook(chat, notebook)

    async def remove_chat_from_notebook(self, chat: ChatSession | str) -> ChatInfo | None:
        """Remove a chat from its Notebook and return its updated info."""

        from gemini_webapi.client import ChatSession

        self._check_account_status(raise_error=True)
        cid = chat.cid if isinstance(chat, ChatSession) else str(chat or "")
        if not cid:
            raise ValueError("A chat session or chat id is required.")

        payload = [None, [["bot_id", "bot_project_metadata"]], [cid]]
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.UPDATE_CONVERSATION,
                    payload=msgspec.json.encode(payload).decode("utf-8"),
                ),
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.UPDATE_CONVERSATION))
        chat_info = None
        for body in bodies:
            chat_item = _extract_chat_item(body)
            if chat_item is not None:
                chat_info = _parse_chat_info(chat_item)
                if chat_info is not None:
                    break
        if chat_info is None:
            detail = rpc_error_detail(response.text, GRPC.UPDATE_CONVERSATION)
            message = f"Failed to remove chat {cid!r} from its notebook"
            if detail:
                message += f": {detail}"
            raise APIError(message, response=response)

        self._cache_chat_notebook_change(cid, None, chat_info)
        if isinstance(chat, ChatSession):
            chat.notebook = None
            chat._notebook_checked = True
        return chat_info
