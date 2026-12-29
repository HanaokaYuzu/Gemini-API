"""Offline tests for the Notebooks feature."""

import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import Cookies, Response

from gemini_webapi import GeminiClient
from gemini_webapi.client import ChatSession
from gemini_webapi.components.chat_mixin import ChatMixin
from gemini_webapi.constants import GRPC
from gemini_webapi.exceptions import APIError, GeminiError
from gemini_webapi.types import (
    AvailableModel,
    ChatInfo,
    Citation,
    DeepResearchDocument,
    Notebook,
    NotebookType,
)
from gemini_webapi.utils.process_session import ProcessSessionClient
from gemini_webapi.utils.protobuf import get_path, get_string, parse_message

NOTEBOOK_ID = "dd528561-1967-4812-bcfe-db039b672668"
RESOURCE = f"notebooks/{NOTEBOOK_ID}"
CHAT_ID = "c_7a1f943168aa84e2"


def _rpc_response(rpcid: GRPC, body: object) -> MagicMock:
    response = MagicMock(spec=Response)
    response.status_code = 200
    response.text = json.dumps([["wrb.fr", rpcid, json.dumps(body), None, None, None, "generic"]])
    return response


def _notebook_entry(
    *,
    title: str = "Study Notebook",
    instructions: list[str] | None = None,
    memory: bool = True,
    notebook_type: int = 3,
    emoji: str = "📖",
) -> list[object]:
    return [
        RESOURCE,
        [
            title,
            None,
            None,
            None,
            None,
            None,
            ["", None, None, ["#D89800", "#4F3500"], ["#7E5700", "#FFD289"]],
            None,
            None,
            None,
            None,
            None,
            [2, None, None, None, notebook_type],
            None,
            [emoji, [100, 0], 0, None, [200, 500_000_000], None, memory],
        ],
        instructions if instructions is not None else [],
        False,
    ]


def _chat_item(
    *,
    cid: str = CHAT_ID,
    title: str = "Notebook chat",
    notebook: str | None = RESOURCE,
) -> list[object]:
    return [cid, title, None, None, None, [100, 0], None, notebook, None, 1]


def _make_chat_info(
    *,
    cid: str = CHAT_ID,
    title: str = "Notebook chat",
    notebook: str | None = None,
) -> ChatInfo:
    return ChatInfo(cid=cid, title=title, timestamp=100.0, notebook=notebook)


class TestNotebookParsing(unittest.TestCase):
    def test_parse_notebook_entry_reads_all_live_fields(self):
        entry = _notebook_entry(
            title="My Notes",
            instructions=["Be concise.", "Answer in English."],
            memory=False,
            notebook_type=3,
            emoji="📘",
        )
        parsed = None
        from gemini_webapi.types.notebook import parse_notebook_entry

        parsed = parse_notebook_entry(entry)
        assert parsed is not None
        assert parsed.id == NOTEBOOK_ID
        assert parsed.title == "My Notes"
        assert parsed.instructions == "Be concise.\nAnswer in English."
        assert parsed.memory_enabled is False
        assert int(parsed.type) == 3
        assert parsed.emoji == "📘"
        assert parsed.created_at == 100.0
        assert parsed.updated_at == 200.5
        assert parsed.colors == [["#D89800", "#4F3500"], ["#7E5700", "#FFD289"]]
        assert parsed.resource_name == RESOURCE
        assert parsed.url == f"https://gemini.google.com/notebook/{NOTEBOOK_ID}"

    def test_normalize_notebook_id_accepts_common_references(self):
        from gemini_webapi.types.notebook import normalize_notebook_id, notebook_resource

        notebook = Notebook(id=NOTEBOOK_ID, title="Test")
        assert normalize_notebook_id(notebook) == NOTEBOOK_ID
        assert normalize_notebook_id(NOTEBOOK_ID) == NOTEBOOK_ID
        assert normalize_notebook_id(RESOURCE) == NOTEBOOK_ID
        assert (
            normalize_notebook_id(f"https://gemini.google.com/notebook/{NOTEBOOK_ID}")
            == NOTEBOOK_ID
        )
        assert normalize_notebook_id("  ") is None
        assert normalize_notebook_id("https://gemini.google.com/") is None
        assert normalize_notebook_id("https://gemini.google.com/notebook/") is None
        assert normalize_notebook_id("notebooks/x/y") is None
        assert notebook_resource(RESOURCE) == RESOURCE
        assert notebook_resource(None) is None


class TestNotebookMixin(unittest.IsolatedAsyncioTestCase):
    async def test_list_notebooks_uses_live_payload_and_parses_entries(self):
        body = [None, None, [_notebook_entry(instructions=["Be concise."])], []]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_NOTEBOOKS, body))
        client = GeminiClient()
        client.language = "vi"
        with patch.object(GeminiClient, "_batch_execute", batch):
            notebooks = await client.list_notebooks()

        assert len(notebooks) == 1
        notebook = notebooks[0]
        assert notebook.id == NOTEBOOK_ID
        assert notebook.title == "Study Notebook"
        assert notebook.instructions == "Be concise."
        assert int(notebook.type) == int(NotebookType.STUDY)
        assert notebook.memory_enabled is True
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.LIST_NOTEBOOKS
        assert json.loads(payloads[0].payload) == [2, ["vi"], 0, None, [2]]
        assert batch.call_args.kwargs["source_path"] == "/notebooks/create"

    async def test_get_notebook_accepts_variants(self):
        body = [_notebook_entry()]
        batch = AsyncMock(return_value=_rpc_response(GRPC.GET_NOTEBOOK, body))
        client = GeminiClient()
        client.language = "vi"
        references = [
            NOTEBOOK_ID,
            RESOURCE,
            f"https://gemini.google.com/notebook/{NOTEBOOK_ID}",
            Notebook(id=NOTEBOOK_ID, title="x"),
        ]
        with patch.object(GeminiClient, "_batch_execute", batch):
            for reference in references:
                notebook = await client.get_notebook(reference)
                assert notebook is not None
                assert notebook.id == NOTEBOOK_ID
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.GET_NOTEBOOK
        assert json.loads(payloads[0].payload) == [RESOURCE, ["vi"], 0]
        assert batch.call_args.kwargs["source_path"] == f"/notebook/{NOTEBOOK_ID}"

    async def test_get_notebook_scopes_source_path_for_authuser(self):
        body = [_notebook_entry()]
        batch = AsyncMock(return_value=_rpc_response(GRPC.GET_NOTEBOOK, body))
        client = GeminiClient(authuser=2)
        with patch.object(GeminiClient, "_batch_execute", batch):
            notebook = await client.get_notebook(NOTEBOOK_ID)
        assert notebook is not None
        assert batch.call_args.kwargs["source_path"] == f"/u/2/notebook/{NOTEBOOK_ID}"

    async def test_create_notebook_uses_live_payload_and_returns_details(self):
        create_response = _rpc_response(GRPC.CREATE_NOTEBOOK, [RESOURCE, True])
        get_response = _rpc_response(GRPC.GET_NOTEBOOK, [_notebook_entry()])
        batch = AsyncMock(side_effect=[create_response, get_response])
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            notebook = await client.create_notebook("Study Notebook", type=NotebookType.STUDY)

        assert notebook.id == NOTEBOOK_ID
        first_payloads = batch.call_args_list[0].args[0]
        assert first_payloads[0].rpcid == GRPC.CREATE_NOTEBOOK
        assert json.loads(first_payloads[0].payload) == [
            [
                "Study Notebook",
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
                [2, None, None, None, 3],
            ]
        ]
        assert batch.call_args_list[0].kwargs["source_path"] == "/notebooks/create"

    async def test_create_notebook_rejects_invalid_inputs(self):
        client = GeminiClient()
        for title, notebook_type in (("   ", 1), ("Title", 99), ("x" * 501, 1)):
            try:
                await client.create_notebook(title, type=notebook_type)
                raise AssertionError("invalid create_notebook input should raise ValueError")
            except ValueError:
                pass

    async def test_update_notebook_preserves_instructions_and_memory(self):
        current_response = _rpc_response(
            GRPC.GET_NOTEBOOK,
            [_notebook_entry(title="Old", instructions=["Keep me."], memory=True)],
        )
        update_response = _rpc_response(GRPC.UPDATE_NOTEBOOK, [True])
        updated_response = _rpc_response(
            GRPC.GET_NOTEBOOK,
            [_notebook_entry(title="Renamed", instructions=["Keep me."], memory=False)],
        )
        batch = AsyncMock(side_effect=[current_response, update_response, updated_response])
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            updated = await client.update_notebook(
                NOTEBOOK_ID, title="Renamed", memory_enabled=False
            )

        assert updated.title == "Renamed"
        assert updated.instructions == "Keep me."
        assert updated.memory_enabled is False
        update_payloads = batch.call_args_list[1].args[0]
        assert update_payloads[0].rpcid == GRPC.UPDATE_NOTEBOOK
        assert json.loads(update_payloads[0].payload) == [
            RESOURCE,
            [
                "Renamed",
                "",
                "Keep me.",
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
                [2, None, None, None, 3],
                None,
                ["📖", None, None, None, None, None, 0],
            ],
        ]
        assert batch.call_args_list[1].kwargs["source_path"] == f"/notebook/{NOTEBOOK_ID}"

    async def test_update_notebook_rejects_missing_notebook(self):
        not_found = MagicMock(spec=Response)
        not_found.status_code = 200
        not_found.text = json.dumps([["wrb.fr", GRPC.GET_NOTEBOOK, None, None, None, [5]]])
        batch = AsyncMock(return_value=not_found)
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            try:
                await client.update_notebook(NOTEBOOK_ID, title="New")
                raise AssertionError("missing notebook update should raise APIError")
            except APIError:
                pass

    async def test_delete_notebook_accepts_empty_success_payload(self):
        batch = AsyncMock(return_value=_rpc_response(GRPC.DELETE_NOTEBOOK, []))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            await client.delete_notebook(NOTEBOOK_ID)

        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.DELETE_NOTEBOOK
        assert json.loads(payloads[0].payload) == [RESOURCE]
        assert batch.call_args.kwargs["source_path"] == f"/notebook/{NOTEBOOK_ID}"

    async def test_delete_notebook_raises_on_refused_or_false_response(self):
        refused = MagicMock(spec=Response)
        refused.status_code = 200
        refused.text = json.dumps([["wrb.fr", GRPC.DELETE_NOTEBOOK, None, None, None, [7]]])
        false_body = _rpc_response(GRPC.DELETE_NOTEBOOK, [False])
        client = GeminiClient()
        for response in (refused, false_body):
            with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
                try:
                    await client.delete_notebook(NOTEBOOK_ID)
                    raise AssertionError("failed notebook delete should raise APIError")
                except APIError:
                    pass

    async def test_attach_and_detach_chat_update_exact_payloads(self):
        attach_response = _rpc_response(
            GRPC.UPDATE_CONVERSATION,
            [None, _chat_item(notebook=RESOURCE)],
        )
        # Accept the nested wrapper shape too (defensive against serialization change).
        nested_detach_response = _rpc_response(
            GRPC.UPDATE_CONVERSATION,
            [None, [_chat_item(notebook=None)]],
        )
        batch = AsyncMock(side_effect=[attach_response, nested_detach_response])
        client = GeminiClient()
        client._recent_chats = [
            _make_chat_info(cid=CHAT_ID, notebook=None),
        ]
        chat = ChatSession(geminiclient=client, cid=CHAT_ID)
        with patch.object(GeminiClient, "_batch_execute", batch):
            info = await client.attach_chat_to_notebook(chat, RESOURCE)
            assert info is not None
            assert info.notebook == NOTEBOOK_ID
            assert chat.notebook == NOTEBOOK_ID
            assert client._recent_chats[0].notebook == NOTEBOOK_ID
            removed = await client.remove_chat_from_notebook(chat)

        assert removed is not None
        assert removed.notebook is None
        assert chat.notebook is None
        assert client._recent_chats[0].notebook is None
        attach_payload = json.loads(batch.call_args_list[0].args[0][0].payload)
        assert attach_payload == [
            None,
            [["bot_id", "bot_project_metadata"]],
            [
                CHAT_ID,
                None,
                None,
                None,
                None,
                None,
                None,
                RESOURCE,
                None,
                None,
                None,
                None,
                None,
                [2],
            ],
        ]
        assert json.loads(batch.call_args_list[1].args[0][0].payload) == [
            None,
            [["bot_id", "bot_project_metadata"]],
            [CHAT_ID],
        ]

    async def test_list_chats_with_notebook_filter_and_pagination(self):
        body = [None, None, [_chat_item()]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATIONS, body))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            chats = await client.list_chats(refresh=True, notebook=RESOURCE)

        assert chats is not None
        assert len(chats) == 1
        assert chats[0].notebook == NOTEBOOK_ID
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.LIST_CONVERSATIONS
        assert json.loads(payloads[0].payload) == [
            26,
            None,
            [None, None, 1, RESOURCE, 1],
        ]
        assert batch.call_args.kwargs["source_path"] == f"/notebook/{NOTEBOOK_ID}"

    async def test_fetch_chat_page_scopes_source_path_for_authuser(self):
        body = [None, None, [_chat_item()]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATIONS, body))
        client = GeminiClient(authuser=2)
        with patch.object(GeminiClient, "_batch_execute", batch):
            await client._fetch_chat_page(10)
            await client._fetch_chat_page(10, notebook=RESOURCE)

        assert batch.call_args_list[0].kwargs["source_path"] == "/u/2/app"
        assert batch.call_args_list[1].kwargs["source_path"] == (f"/u/2/notebook/{NOTEBOOK_ID}")

    async def test_list_chats_with_notebook_fetches_fresh_cache_without_refresh(self):
        body = [None, None, [_chat_item()]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATIONS, body))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            chats = await client.list_chats(notebook=RESOURCE)

        assert chats is not None
        assert [chat.cid for chat in chats] == [CHAT_ID]
        assert batch.await_count == 1
        payloads = batch.call_args.args[0]
        assert json.loads(payloads[0].payload) == [
            26,
            None,
            [None, None, 1, RESOURCE, 1],
        ]

    async def test_list_chats_with_notebook_paginates_separate_cache(self):
        first_body = [None, "token-1", [_chat_item(cid="c_1", title="One")]]
        second_body = [None, None, [_chat_item(cid="c_2", title="Two")]]
        batch = AsyncMock(
            side_effect=[
                _rpc_response(GRPC.LIST_CONVERSATIONS, first_body),
                _rpc_response(GRPC.LIST_CONVERSATIONS, second_body),
            ]
        )
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            chats = await client.list_chats(limit=2, notebook=RESOURCE)

        assert chats is not None
        assert [chat.cid for chat in chats] == ["c_1", "c_2"]
        second_payload = json.loads(batch.call_args_list[1].args[0][0].payload)
        assert second_payload == [20, "token-1", [None, None, 1, RESOURCE, 1]]

    async def test_get_chat_notebook_uses_single_chat_lookup(self):
        body = [None, None, [_chat_item()]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATIONS, body))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            notebook_id = await client.get_chat_notebook(CHAT_ID)

        assert notebook_id == NOTEBOOK_ID
        payloads = batch.call_args.args[0]
        assert json.loads(payloads[0].payload) == [
            1,
            None,
            [None, None, 1, None, 1, CHAT_ID],
        ]
        assert batch.call_args.kwargs["source_path"] == f"/app/{CHAT_ID.removeprefix('c_')}"

    async def test_get_chat_notebook_scopes_source_path_for_authuser(self):
        body = [None, None, [_chat_item()]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATIONS, body))
        client = GeminiClient(authuser=2)
        with patch.object(GeminiClient, "_batch_execute", batch):
            await client.get_chat_notebook(CHAT_ID)

        assert batch.call_args.kwargs["source_path"] == (f"/u/2/app/{CHAT_ID.removeprefix('c_')}")

    async def test_read_chat_parses_notebook_from_turn(self):
        turn = [
            [CHAT_ID, "r_123"],
            None,
            [["Hello"]],
            None,
            None,
            None,
            None,
            RESOURCE,
        ]
        body = [[turn], None, None, []]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_CONVERSATION_TURNS, body))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            history = await client.read_chat(CHAT_ID)

        assert history is not None
        assert history.notebook == NOTEBOOK_ID
        assert history.turns
        assert history.turns[0].text == "Hello"


class TestNotebookSessionAndTransport(unittest.IsolatedAsyncioTestCase):
    async def test_chat_session_normalizes_notebook_and_reset_clears_it(self):
        client = GeminiClient()
        chat = ChatSession(
            geminiclient=client,
            cid=CHAT_ID,
            notebook=f"https://gemini.google.com/notebook/{NOTEBOOK_ID}",
        )
        assert chat.notebook == NOTEBOOK_ID
        assert chat._notebook_checked is True
        chat._reset_context()
        assert chat.notebook is None
        assert chat._notebook_checked is False

    async def test_resolve_chat_notebook_auto_detects_once(self):
        client = GeminiClient()
        chat = ChatSession(geminiclient=client, cid=CHAT_ID)
        lookup = AsyncMock(return_value=NOTEBOOK_ID)
        with patch.object(GeminiClient, "get_chat_notebook", lookup):
            resolved = await client._resolve_chat_notebook(chat, None, False)
            again = await client._resolve_chat_notebook(chat, None, False)

        assert resolved == NOTEBOOK_ID
        assert again == NOTEBOOK_ID
        assert chat.notebook == NOTEBOOK_ID
        lookup.assert_awaited_once_with(CHAT_ID)

    async def test_resolve_chat_notebook_propagates_lookup_errors_and_retries(self):
        client = GeminiClient()
        chat = ChatSession(geminiclient=client, cid=CHAT_ID)
        lookup = AsyncMock(side_effect=[APIError("transient"), NOTEBOOK_ID])
        with patch.object(GeminiClient, "get_chat_notebook", lookup):
            try:
                await client._resolve_chat_notebook(chat, None, False)
                raise AssertionError("lookup failure should propagate")
            except APIError:
                pass
            assert chat._notebook_checked is False
            resolved = await client._resolve_chat_notebook(chat, None, False)

        assert resolved == NOTEBOOK_ID
        assert chat.notebook == NOTEBOOK_ID
        assert lookup.await_count == 2

    async def test_resolve_chat_notebook_rejects_temporary_combo(self):
        client = GeminiClient()
        chat = ChatSession(geminiclient=client, notebook=NOTEBOOK_ID)
        for target in (None, chat):
            try:
                await client._resolve_chat_notebook(target, RESOURCE, True)
                raise AssertionError("temporary + notebook should raise ValueError")
            except ValueError:
                pass

    async def test_generate_rejects_conflicting_notebooks(self):
        client = GeminiClient()
        chat = ChatSession(geminiclient=client, notebook=NOTEBOOK_ID)
        other = "notebooks/11111111-1111-1111-1111-111111111111"

        async def fake_init(current):
            current._running = True

        with patch("gemini_webapi.utils.decorators._init_client", AsyncMock(side_effect=fake_init)):
            try:
                async for _ in client._generate(
                    prompt="Hi",
                    model=None,
                    chat=chat,
                    temporary=False,
                    notebook=other,
                ):
                    pass
                raise AssertionError("conflicting notebook should raise ValueError")
            except ValueError:
                pass

    async def test_process_session_context_sets_notebook_field_20(self):
        session = ProcessSessionClient(
            MagicMock(),
            language="vi",
            build_label=None,
            server_token=None,
            api_key=None,
        )
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="test",
            display_name="Test",
            description="",
            capacity=1,
        )
        frame = session._context_payload(
            model,
            chat_metadata=None,
            temporary=False,
            notebook=RESOURCE,
        )
        message = parse_message(frame)
        assert get_string(message, [1, 8, 5, 1, 20]) == RESOURCE

        plain = session._context_payload(
            model,
            chat_metadata=None,
            temporary=False,
        )
        plain_message = parse_message(plain)
        conversation = get_path(plain_message, [1, 8, 5, 1])
        assert isinstance(conversation, dict)
        assert 20 not in conversation

    async def test_chat_mixin_parse_chat_info_reads_notebook(self):
        chat = ChatMixin._parse_chat_list([None, None, [_chat_item()]])[0][0]
        assert chat.notebook == NOTEBOOK_ID


class TestDeepResearchExportToNotebook(unittest.IsolatedAsyncioTestCase):
    def test_document_to_html_converts_markdown_and_escapes_html(self):
        from gemini_webapi.types.research import _markdown_to_html

        document = DeepResearchDocument(
            id="im_1",
            title="Report",
            content=(
                "# Title\n\n"
                "Text with **bold**, *italic*, `code`, <script>x</script> "
                "and [cite: 1, 2].\n\n"
                "| Name | Value |\n|---|---|\n| A | 1 |\n\n"
                "- one\n- two\n"
            ),
            sources=[Citation(id=1, title="Source", url="https://example.com/a?b=1")],
        )
        rendered = document.to_html()
        assert "<h1>Title</h1>" in rendered
        assert "<strong>bold</strong>" in rendered
        assert "<em>italic</em>" in rendered
        assert "<code>code</code>" in rendered
        assert "&lt;script&gt;x&lt;/script&gt;" in rendered
        assert "<sup>1, 2</sup>" in rendered
        assert "<table><thead><tr><th>Name</th><th>Value</th></tr></thead>" in rendered
        assert "<td>A</td>" in rendered
        assert "<ul><li>one</li><li>two</li></ul>" in rendered
        assert "<h2>Sources</h2>" in rendered
        assert '<a href="https://example.com/a?b=1">Source</a>' in rendered
        assert _markdown_to_html("---") == "<hr>"

    async def test_export_uploads_document_and_adds_notebook_source(self):
        document = DeepResearchDocument(
            id="im_1",
            title="Green Tea Report",
            content="# Summary\n\nGreen tea is [cite: 1].",
            sources=[Citation(id=1, title="NCCIH", url="https://nccih.nih.gov")],
        )
        drive_response = MagicMock(spec=Response)
        drive_response.status_code = 200
        drive_response.text = '{"id": "drive_doc_1"}'
        client = GeminiClient(authuser=2)
        client.drive_api_key = "drive-api-key"
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com")
        jar.set("__Secure-1PAPISID", "sapisid1", domain=".google.com", secure=True)
        fake_client = MagicMock()
        fake_client.cookies = jar
        post_mock = AsyncMock(return_value=drive_response)
        fake_client.post = post_mock
        client.client = fake_client
        batch = AsyncMock(
            return_value=_rpc_response(
                GRPC.ADD_NOTEBOOK_SOURCE,
                ["https://docs.google.com/document/d/drive_doc_1"],
            )
        )
        with (
            patch.object(
                GeminiClient,
                "fetch_deep_research_document",
                AsyncMock(return_value=document),
            ),
            patch.object(GeminiClient, "_batch_execute", batch),
        ):
            url = await client.export_deep_research_to_notebook("c_research_1", RESOURCE)

        assert url == "https://docs.google.com/document/d/drive_doc_1"
        assert post_mock.await_args is not None
        assert post_mock.await_args.args[0].endswith("?authuser=2")
        post_kwargs = post_mock.await_args.kwargs
        assert post_kwargs["headers"]["X-Goog-AuthUser"] == "2"
        assert post_kwargs["params"]["uploadType"] == "multipart"
        assert post_kwargs["params"]["fields"] == "id"
        assert post_kwargs["params"]["key"] == "drive-api-key"
        assert post_kwargs["headers"]["Authorization"].startswith("SAPISIDHASH ")
        content_type = post_kwargs["headers"]["Content-Type"]
        assert content_type.startswith("multipart/related; boundary=")
        boundary = content_type.split('boundary="', 1)[1].rstrip('"')
        assert len(boundary) == 28
        assert boundary.startswith("-------")
        assert boundary[7:].isdigit()
        body = post_kwargs["data"]
        assert body.startswith(f"\r\n--{boundary}\r\n")
        assert f"\r\n--{boundary}\r\n" in body
        assert body.endswith(f"\r\n--{boundary}--")
        assert "Green Tea Report" in body
        assert "application/vnd.google-apps.document" in body
        assert "<h1>Summary</h1>" in body
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.ADD_NOTEBOOK_SOURCE
        assert json.loads(payloads[0].payload) == [
            RESOURCE,
            "Green Tea Report",
            None,
            "https://docs.google.com/document/d/drive_doc_1",
        ]
        assert batch.call_args.kwargs["source_path"] == "/u/2/app/research_1"

    async def test_export_raises_when_report_missing(self):
        client = GeminiClient()
        client.client = MagicMock()
        client.client.post = AsyncMock()
        with patch.object(
            GeminiClient,
            "fetch_deep_research_document",
            AsyncMock(return_value=None),
        ):
            try:
                await client.export_deep_research_to_notebook("c_missing", RESOURCE)
                raise AssertionError("missing report should raise GeminiError")
            except GeminiError:
                pass
        client.client.post.assert_not_awaited()

    async def test_export_rejects_invalid_notebook(self):
        client = GeminiClient()
        try:
            await client.export_deep_research_to_notebook("c_1", "not-a-notebook")
            raise AssertionError("invalid notebook reference should raise ValueError")
        except ValueError:
            pass


class TestNotebookCLIParser(unittest.TestCase):
    def test_notebook_commands_and_options_parse(self):
        from gemini_webapi.cli import build_parser

        base = ["--cookies-json", "cookies.json"]
        parser = build_parser()
        assert parser.parse_args([*base, "notebooks", "list"]).notebooks_command == "list"
        create = parser.parse_args([*base, "notebooks", "create", "My Notebook", "--type", "study"])
        assert create.title == "My Notebook"
        assert create.type == "study"
        update = parser.parse_args(
            [
                *base,
                "notebooks",
                "update",
                NOTEBOOK_ID,
                "--instructions",
                "Be concise",
                "--memory",
                "off",
            ]
        )
        assert update.notebook == NOTEBOOK_ID
        assert update.memory == "off"
        assert update.instructions == "Be concise"
        assert parser.parse_args([*base, "notebooks", "chats", NOTEBOOK_ID, "--all"]).all
        attach = parser.parse_args([*base, "notebooks", "attach", CHAT_ID, NOTEBOOK_ID])
        assert attach.chat_id == CHAT_ID
        assert attach.notebook == NOTEBOOK_ID
        ask = parser.parse_args([*base, "ask", "--notebook", NOTEBOOK_ID, "Hello"])
        assert ask.notebook == NOTEBOOK_ID
        reply = parser.parse_args([*base, "reply", "--notebook", NOTEBOOK_ID, CHAT_ID, "Hi"])
        assert reply.notebook == NOTEBOOK_ID
        list_args = parser.parse_args([*base, "list", "--notebook", NOTEBOOK_ID])
        assert list_args.notebook == NOTEBOOK_ID
        export = parser.parse_args([*base, "research", "export-notebook", CHAT_ID, NOTEBOOK_ID])
        assert export.research_command == "export-notebook"
        assert export.chat_id == CHAT_ID
        assert export.notebook == NOTEBOOK_ID


if __name__ == "__main__":
    unittest.main()
