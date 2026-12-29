import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from gemini_webapi import GeminiClient, logger, set_log_level
from gemini_webapi.constants import GRPC, AccountStatus
from gemini_webapi.exceptions import AuthError, GeminiError
from gemini_webapi.types import (
    Candidate,
    Citation,
    DeepResearchDocument,
    DeepResearchPlan,
    DeepResearchResult,
    ModelOutput,
)

logging.getLogger("asyncio").setLevel(logging.ERROR)
set_log_level("DEBUG")


class TestResearchMixin(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        cookies: str | dict[str, str] = os.getenv("GEMINI_COOKIES") or {
            name: value
            for name, value in {
                "__Secure-1PSID": os.getenv("SECURE_1PSID", ""),
                "__Secure-1PSIDTS": os.getenv("SECURE_1PSIDTS", ""),
            }.items()
            if value
        }
        self.geminiclient = GeminiClient(cookies=cookies or None, verify=False)

        try:
            await self.geminiclient.init(auto_refresh=False, verbose=True)
        except AuthError as e:
            self.skipTest(e)

        if self.geminiclient.account_status != AccountStatus.AVAILABLE:
            # Initialization no longer fails without usable cookies - it falls back to a guest
            # session, which has no history, no uploads and no model choice, so every test here
            # would fail for the wrong reason
            self.skipTest(
                f"No usable account: {self.geminiclient.account_status.name} - "
                f"{self.geminiclient.account_status.description}"
            )

    async def asyncTearDown(self):
        await self.geminiclient.close()

    @logger.catch(reraise=True)
    async def test_create_research_plan(self):
        prompt = "What are the latest advancements in quantum computing research?"
        try:
            output = await self.geminiclient.create_deep_research_plan(prompt)
        except GeminiError as e:
            self.skipTest(e)

        logger.debug(f"Deep research plan: {output}")

    @logger.catch(reraise=True)
    async def test_full_research_flow(self):
        prompt = (
            "Compare the top 3 most popular language models providers and their exclusive features."
        )
        result = await self.geminiclient.deep_research(prompt)
        assert result.done, "research did not complete"
        logger.debug(f"Deep research result: {result.text}")
        if document := result.document:
            logger.debug(f"Report: {len(document.content)} chars, {len(document.sources)} sources")


class TestDeepResearchPolling(unittest.IsolatedAsyncioTestCase):
    def _output(
        self,
        *,
        status: int | None,
        content: str = "",
    ) -> ModelOutput:
        return ModelOutput(
            metadata=["c_test", "r_test"],
            candidates=[
                Candidate(
                    rcid="rc_test",
                    text="Deep research update",
                    deep_research_document=DeepResearchDocument(
                        id="doc_test",
                        title="Test report",
                        content=content,
                    ),
                    completion_status=status,
                )
            ],
        )

    async def test_wait_keeps_polling_while_server_reports_running_past_timeout(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        running_a = self._output(status=1)
        running_b = self._output(status=1)
        completed = self._output(status=2, content="# Report\n\nDone.")
        client.fetch_latest_chat_response = AsyncMock(side_effect=[running_a, running_b, completed])

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 5.0, 30.0, 35.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, timeout=10.0)

        assert result.done is True
        assert result.document is not None
        assert result.document.content == "# Report\n\nDone."
        assert sleep_mock.await_count == 2
        assert all(call.args[0] == 15.0 for call in sleep_mock.await_args_list)

    async def test_wait_default_timeout_uses_client_timeout(self):
        client = GeminiClient()
        client.timeout = 7.0
        plan = DeepResearchPlan(cid="c_test")
        client.fetch_latest_chat_response = AsyncMock(side_effect=[None, None])

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 3.0, 8.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan)

        assert result.done is False
        assert sleep_mock.await_count == 1

    async def test_wait_enforces_live_minimum_poll_interval(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        client.fetch_latest_chat_response = AsyncMock(
            side_effect=[self._output(status=1), self._output(status=2, content="Done")]
        )
        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 1.0, 2.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, poll_interval=1.0, timeout=100.0)

        assert result.done is True
        sleep_mock.assert_awaited_once_with(10.0)

    def test_model_output_exposes_completion_status(self):
        assert self._output(status=1).completion_status == 1
        assert self._output(status=2, content="Done").completion_status == 2

    async def test_wait_times_out_after_repeated_unconfirmed_polls(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        client.fetch_latest_chat_response = AsyncMock(side_effect=[None, None])

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 4.0, 11.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, poll_interval=1.0, timeout=10.0)

        assert result.done is False
        assert sleep_mock.await_count == 1

    async def test_wait_times_out_placeholder_without_server_status(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        placeholder = self._output(status=None)
        client.fetch_latest_chat_response = AsyncMock(return_value=placeholder)

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 4.0, 11.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, timeout=10.0)

        assert result.done is False
        assert sleep_mock.await_count == 1

    async def test_wait_stops_when_completed_status_has_no_report(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        finished = self._output(status=2)
        client.fetch_latest_chat_response = AsyncMock(return_value=finished)

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 1.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, timeout=10.0)

        assert result.done is False
        sleep_mock.assert_not_awaited()

    async def test_wait_stops_early_when_server_marks_research_stopped(self):
        client = GeminiClient()
        plan = DeepResearchPlan(cid="c_test")
        stopped = self._output(status=3)
        client.fetch_latest_chat_response = AsyncMock(return_value=stopped)

        with (
            patch(
                "gemini_webapi.components.research_mixin.time.time",
                side_effect=[0.0, 1.0],
            ),
            patch(
                "gemini_webapi.components.research_mixin.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep_mock,
        ):
            result = await client.wait_for_deep_research(plan, poll_interval=1.0, timeout=600.0)

        assert result.done is False
        sleep_mock.assert_not_awaited()

    async def test_read_chat_exposes_completion_status_for_running_research(self):
        candidate: list[object] = [None] * 31
        candidate[0] = "rc_run"
        candidate[1] = ["Đang tiến hành nghiên cứu."]
        candidate[8] = [1]
        candidate[9] = "en"
        candidate[12] = [None] * 8
        candidate[30] = [
            [
                "im_doc",
                None,
                "Test report",
                "agency-placeholder-task-id",
                "",
                [{"70": 3}],
                None,
                None,
                [],
                "im_doc",
                3,
                None,
                False,
                None,
                None,
                None,
                None,
                ["", [{"70": 3}], None, []],
            ]
        ]
        turn = [
            ["c_run", "r_run"],
            None,
            [
                ["Start research", None, None, None, [[]]],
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
        response = SimpleNamespace(
            text=json.dumps(
                [["wrb.fr", GRPC.LIST_CONVERSATION_TURNS, json.dumps([[turn], None, None])]]
            )
        )
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=response)):
            history = await client.read_chat("c_run")

        assert history is not None
        model_output = history.turns[0].model_output
        assert model_output is not None
        parsed = model_output.candidates[0]
        assert parsed.completion_status == 1
        assert parsed.deep_research_document is not None
        assert parsed.deep_research_document.ready is False


class TestDeepResearchExport(unittest.TestCase):
    def _document(self, content: str | None = None) -> DeepResearchDocument:
        return DeepResearchDocument(
            id="doc_1",
            title="Báo cáo: Python / 3.13",
            content=content
            if content is not None
            else ("# Heading\n\nHello **world** [cite: 1].\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"),
            sources=[Citation(id=1, title="Python", url="https://python.org")],
        )

    def test_export_markdown_appends_sources(self):
        document = self._document()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.md"
            saved = document.export(target)

            assert saved == str(target.resolve())
            text = target.read_text(encoding="utf-8")
            assert "# Heading" in text
            assert "## Sources" in text
            assert "1. [Python](https://python.org)" in text

    def test_export_json_contains_structured_document(self):
        document = self._document()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            document.export(target)

            payload = json.loads(target.read_text(encoding="utf-8"))
            assert payload["id"] == "doc_1"
            assert payload["title"] == document.title
            assert payload["content"] == document.content
            assert payload["sources"][0]["url"] == "https://python.org"

    def test_export_appends_extension_when_path_has_no_suffix(self):
        document = self._document()
        with tempfile.TemporaryDirectory() as directory:
            saved = document.export(Path(directory) / "report")
            assert saved == str((Path(directory) / "report.md").resolve())

            saved_json = document.export(Path(directory) / "notes", format="json")
            assert saved_json == str((Path(directory) / "notes.json").resolve())
            assert (Path(directory) / "notes.json").exists()

    def test_export_accepts_leading_dot_format_and_rejects_conflicts(self):
        document = self._document()
        with tempfile.TemporaryDirectory() as directory:
            saved = document.export(Path(directory) / "notes", format=".json")
            assert saved == str((Path(directory) / "notes.json").resolve())

            for call in (
                lambda: document.export(Path(directory) / "report", format="pdf"),
                lambda: document.export(Path(directory) / "report.pdf"),
                lambda: document.export(Path(directory) / "report.txt"),
                lambda: document.export(Path(directory) / "report.json", format="md"),
                lambda: document.export(Path(directory)),
            ):
                raised = False
                try:
                    call()
                except ValueError:
                    raised = True
                assert raised

        empty = self._document(content="")
        raised = False
        try:
            empty.export_text("md")
        except ValueError:
            raised = True
        assert raised

    def test_result_export_delegates_to_finished_document(self):
        document = self._document()
        result = DeepResearchResult(
            plan=DeepResearchPlan(cid="c_test"),
            final_output=ModelOutput(
                metadata=["c_test", "r_test"],
                candidates=[
                    Candidate(
                        rcid="rc_test",
                        text="Done",
                        deep_research_document=document,
                        completion_status=2,
                    )
                ],
            ),
            done=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.json"
            assert result.export(target) == str(target.resolve())
            assert json.loads(target.read_text(encoding="utf-8"))["title"] == document.title

        raised = False
        try:
            DeepResearchResult(plan=DeepResearchPlan(cid="c_test")).export("unused.md")
        except ValueError:
            raised = True
        assert raised


if __name__ == "__main__":
    unittest.main()
