import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from gemini_webapi.cli import build_parser
from gemini_webapi.utils import (
    load_cookies_file,
    load_netscape_cookies_file,
    save_cookies_file,
    save_netscape_cookies_file,
)


@unittest.skipUnless(
    os.getenv("SECURE_1PSID"),
    "Skipped: SECURE_1PSID not set (live credential required)",
)
class TestCLITool(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls._cookie_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        cookies = {
            "__Secure-1PSID": os.getenv("SECURE_1PSID", ""),
            "__Secure-1PSIDTS": os.getenv("SECURE_1PSIDTS", ""),
        }
        Path(cls._cookie_path).write_text(json.dumps(cookies), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        with contextlib.suppress(OSError):
            os.unlink(cls._cookie_path)

    def _parse(self, *argv):
        parser = build_parser()
        return parser.parse_args(
            [
                "--cookies-json",
                self._cookie_path,
                "--no-persist",
                "--skip-verify",
                *argv,
            ]
        )

    async def test_cli_ask_stream(self):
        from gemini_webapi.cli import cmd_ask

        args = self._parse("ask", "Give me a inspiring idea for web development")
        result = await cmd_ask(args)
        assert result == 0

    async def test_cli_models(self):
        from gemini_webapi.cli import cmd_models

        args = self._parse("models")
        result = await cmd_models(args)
        assert result == 0

    async def test_cli_list_chats(self):
        from gemini_webapi.cli import cmd_list

        args = self._parse("list")
        result = await cmd_list(args)
        assert result == 0

    async def test_cli_inspect(self):
        from gemini_webapi.cli import cmd_inspect

        args = self._parse("inspect")
        result = await cmd_inspect(args)
        assert result == 0


class TestCLICookieFile(unittest.TestCase):
    def test_cookie_file_option_is_required(self):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                build_parser().parse_args(["models"])
        except SystemExit:
            return
        raise AssertionError("--cookies-json or --cookies-netscape should be required")

    def test_cookie_file_options_are_mutually_exclusive(self):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                build_parser().parse_args(
                    [
                        "--cookies-json",
                        "cookies.json",
                        "--cookies-netscape",
                        "cookies.txt",
                        "models",
                    ]
                )
        except SystemExit:
            return
        raise AssertionError("cookie file options should be mutually exclusive")

    def test_cookies_netscape_option_is_accepted(self):
        args = build_parser().parse_args(["--cookies-netscape", "cookies.txt", "models"])
        assert args.cookies_netscape == "cookies.txt"
        assert args.cookies_json is None

    def test_build_client_loads_netscape_cookies(self):
        from gemini_webapi.cli import _build_client

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "# Netscape HTTP Cookie File\n"
                ".google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSID\tpsid\n"
                "#HttpOnly_.google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSIDTS\tpsidts\n"
                ".google.com\tTRUE\t/\tTRUE\t4102444800\tSAPISID\tsapisid\n",
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--cookies-netscape", str(path), "--skip-verify", "models"]
            )
            with patch("gemini_webapi.cli.GeminiClient") as client_cls:
                client, cookies = _build_client(args)

        assert client is client_cls.return_value
        assert cookies == {
            "__Secure-1PSID": "psid",
            "__Secure-1PSIDTS": "psidts",
            "SAPISID": "sapisid",
        }
        assert client_cls.call_args.kwargs["cookies"] == cookies

    def test_list_limit_rejects_negative_values(self):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                build_parser().parse_args(
                    ["--cookies-json", "cookies.json", "list", "--limit", "-1"]
                )
            except SystemExit:
                return
        raise AssertionError("negative list --limit should be rejected")

    def test_list_limit_accepts_non_negative_values(self):
        args = build_parser().parse_args(
            ["--cookies-json", "cookies.json", "list", "--limit", "50", "--refresh"]
        )
        assert args.limit == 50
        assert args.refresh is True

    def test_list_all_option_is_accepted(self):
        args = build_parser().parse_args(["--cookies-json", "cookies.json", "list", "--all"])
        assert args.all is True

    def test_list_all_and_limit_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                build_parser().parse_args(
                    ["--cookies-json", "cookies.json", "list", "--all", "--limit", "5"]
                )
            except SystemExit:
                return
        raise AssertionError("list --all and --limit should be mutually exclusive")

    def test_load_cookie_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.json"
            for payload in (
                {"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "psidts"},
                {"cookies": {"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "psidts"}},
                {
                    "cookies": [
                        {"name": "__Secure-1PSID", "value": "psid"},
                        {"name": "__Secure-1PSIDTS", "value": "psidts"},
                    ]
                },
                [
                    {"name": "__Secure-1PSID", "value": "psid"},
                    {"name": "__Secure-1PSIDTS", "value": "psidts"},
                ],
            ):
                path.write_text(json.dumps(payload), encoding="utf-8")
                assert load_cookies_file(path) == {
                    "__Secure-1PSID": "psid",
                    "__Secure-1PSIDTS": "psidts",
                }

    def test_load_cookie_objects_skips_non_google_and_expired_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.json"
            path.write_text(
                json.dumps(
                    {
                        "cookies": [
                            {
                                "name": "__Secure-1PSID",
                                "value": "psid",
                                "domain": ".google.com",
                            },
                            {
                                "name": "sessionid",
                                "value": "other-site-secret",
                                "domain": "example.com",
                            },
                            {
                                "name": "__Secure-1PSIDTS",
                                "value": "old",
                                "domain": ".google.com",
                                "expires": 1,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            assert load_cookies_file(path) == {"__Secure-1PSID": "psid"}

    def test_save_cookie_file_persists_changed_values(self):
        from curl_cffi.requests import Cookies

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.json"
            jar = Cookies()
            jar.set("__Secure-1PSIDTS", "new", domain=".google.com", secure=True)
            jar.set("other_site", "secret", domain="example.com", secure=True)
            changed = save_cookies_file(path, {"__Secure-1PSIDTS": "old"}, jar)
            assert changed == ["__Secure-1PSIDTS"]
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert saved["cookies"]["__Secure-1PSIDTS"] == "new"
            assert "other_site" not in saved["cookies"]

    def test_load_netscape_cookie_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "\r\n".join(
                    (
                        "# Netscape HTTP Cookie File",
                        "# This file was generated by Cookie-Editor",
                        "",
                        ".google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSID\tpsid",
                        "#HttpOnly_.google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSIDTS\tpsidts",
                        ".google.com\tTRUE\t/\tFALSE\t0\tsession_cookie\tsession-value",
                        "example.com\tFALSE\t/\tFALSE\t4102444800\tother_site\tsecret",
                        ".google.com\tTRUE\t/\tTRUE\t1\texpired_google\told",
                    )
                ),
                encoding="utf-8",
            )
            assert load_netscape_cookies_file(path) == {
                "__Secure-1PSID": "psid",
                "__Secure-1PSIDTS": "psidts",
                "session_cookie": "session-value",
            }

    def test_load_netscape_rejects_malformed_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "# Netscape HTTP Cookie File\n.google.com\tTRUE\t/\tTRUE\n",
                encoding="utf-8",
            )
            raised = False
            try:
                load_netscape_cookies_file(path)
            except ValueError as exc:
                raised = "Invalid Netscape cookie line" in str(exc)
            assert raised

    def test_save_netscape_cookie_file_persists_changed_values(self):
        from curl_cffi.requests import Cookies

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "# Netscape HTTP Cookie File\n"
                ".google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSID\tpsid\n"
                "#HttpOnly_.google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSIDTS\told\n"
                "example.com\tFALSE\t/\tFALSE\t4102444800\tother_site\tsecret\n",
                encoding="utf-8",
            )
            jar = Cookies()
            jar.set("__Secure-1PSIDTS", "new", domain=".google.com", secure=True)
            jar.set("other_site", "secret", domain="example.com", secure=True)
            changed = save_netscape_cookies_file(
                path,
                {"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "old"},
                jar,
            )
            assert changed == ["__Secure-1PSIDTS"]
            assert load_netscape_cookies_file(path) == {
                "__Secure-1PSID": "psid",
                "__Secure-1PSIDTS": "new",
            }
            text = path.read_text(encoding="utf-8")
            assert text.startswith("# Netscape HTTP Cookie File")
            assert "#HttpOnly_.google.com" in text
            assert "example.com" not in text


class TestCLINetscapePersistence(unittest.IsolatedAsyncioTestCase):
    async def test_cleanup_persists_netscape_file(self):
        from curl_cffi.requests import Cookies

        from gemini_webapi.cli import _cleanup

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "# Netscape HTTP Cookie File\n"
                ".google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSID\tpsid\n"
                ".google.com\tTRUE\t/\tTRUE\t4102444800\t__Secure-1PSIDTS\told\n",
                encoding="utf-8",
            )
            original = load_netscape_cookies_file(path)
            jar = Cookies()
            jar.set("__Secure-1PSIDTS", "new", domain=".google.com", secure=True)
            client = MagicMock()
            client.cookies = jar
            client.close = AsyncMock()
            args = build_parser().parse_args(["--cookies-netscape", str(path), "models"])

            await _cleanup(client, args, original)

            assert load_netscape_cookies_file(path)["__Secure-1PSIDTS"] == "new"
            client.close.assert_awaited_once()


class TestCLIDownload(unittest.IsolatedAsyncioTestCase):
    async def test_download_rejects_untrusted_url(self):
        from gemini_webapi.cli import cmd_download

        args = build_parser().parse_args(
            ["--cookies-json", "unused.json", "download", "https://evil.example/image.png"]
        )
        raised = False
        try:
            await cmd_download(args)
        except SystemExit as exc:
            raised = "HTTPS Google" in str(exc)
        assert raised

    async def test_download_reuses_image_save(self):
        from gemini_webapi.cli import cmd_download

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.png"
            output.write_bytes(b"image")
            args = build_parser().parse_args(
                [
                    "--cookies-json",
                    "unused.json",
                    "--no-persist",
                    "download",
                    "https://lh3.googleusercontent.com/abc",
                    "-o",
                    str(output),
                ]
            )
            client = MagicMock()
            client._live_client = object()
            client.close = AsyncMock()
            image = MagicMock()
            image.save = AsyncMock(return_value=str(output.resolve()))
            with (
                patch(
                    "gemini_webapi.cli._init_client",
                    AsyncMock(return_value=(client, {})),
                ),
                patch("gemini_webapi.cli.Image", return_value=image) as image_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = await cmd_download(args)

        assert result == 0
        assert image_cls.call_args.kwargs["url"].endswith("=s2048")
        assert image.save.await_args is not None
        assert image.save.await_args.kwargs["filename"] == "output.png"
        client.close.assert_awaited_once()


class TestCLINewCommands(unittest.IsolatedAsyncioTestCase):
    def _parse(self, *argv):
        return build_parser().parse_args(["--cookies-json", "unused.json", "--no-persist", *argv])

    async def test_ask_temporary_and_task_mode_flags_are_forwarded(self):
        from gemini_webapi.cli import cmd_ask
        from gemini_webapi.types import Candidate, ModelOutput

        output = ModelOutput(
            metadata=["c_abc"],
            candidates=[Candidate(rcid="rc_1", text="done")],
        )
        client = MagicMock()
        client.close = AsyncMock()
        client.generate_content = AsyncMock(return_value=output)
        args = self._parse("ask", "hello", "--no-stream", "--temporary", "--task-mode")
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = await cmd_ask(args)
        assert result == 0
        call = client.generate_content.await_args
        assert call is not None
        kwargs = call.kwargs
        assert kwargs["temporary"] is True
        assert kwargs["task_mode"] is True
        client.close.assert_awaited_once()

    async def test_edit_forwards_turn_index_to_chat_session(self):
        from gemini_webapi.cli import cmd_edit
        from gemini_webapi.types import Candidate, ModelOutput

        output = ModelOutput(
            metadata=["c_abc"],
            candidates=[Candidate(rcid="rc_1", text="edited")],
        )
        client = MagicMock()
        client.close = AsyncMock()
        chat = MagicMock()
        chat.edit_prompt = AsyncMock(return_value=output)
        client.start_chat.return_value = chat
        args = self._parse("edit", "c_abc", "new prompt", "--no-stream", "--turn-index", "1")
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            result = await cmd_edit(args)
        assert result == 0
        client.start_chat.assert_called_once_with(cid="c_abc", model=None)
        chat.edit_prompt.assert_awaited_once_with(
            "new prompt", files=None, temporary=False, turn_index=1
        )
        assert "edited" in out.getvalue()
        client.close.assert_awaited_once()

    async def test_image_edit_uses_generated_image_from_history(self):
        from types import SimpleNamespace

        from gemini_webapi.cli import cmd_image_edit
        from gemini_webapi.types import Candidate, GeneratedImage, ModelOutput

        output = ModelOutput(metadata=["c_abc"], candidates=[Candidate(rcid="rc_1", text="")])
        image = GeneratedImage(url="https://example.invalid/preview.png")
        client = MagicMock()
        client.close = AsyncMock()
        client.read_chat = AsyncMock(
            return_value=SimpleNamespace(
                turns=[
                    SimpleNamespace(
                        role="model",
                        model_output=SimpleNamespace(images=[image]),
                    )
                ]
            )
        )
        args = self._parse("image-edit", "c_abc", "Add a tiny hat")
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            patch.object(GeneratedImage, "edit", AsyncMock(return_value=output)) as edit_mock,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = await cmd_image_edit(args)
        assert result == 0
        client.read_chat.assert_awaited_once_with("c_abc", limit=10)
        edit_mock.assert_awaited_once_with("Add a tiny hat")
        client.close.assert_awaited_once()

    async def test_quota_prints_pools_and_extra_features(self):
        from gemini_webapi.cli import cmd_quota

        client = MagicMock()
        client.close = AsyncMock()
        client.fetch_usage_info = AsyncMock(
            return_value={
                "subscription_tier": "Pro",
                "pools": [
                    {
                        "window": "weekly",
                        "usage_percentage": 12,
                        "remaining_credits": 88,
                        "window_refreshes_at": "2026-12-20T00:00:00Z",
                    }
                ],
            }
        )
        client.extra_quota = {"is_blocked": False, "usage_percentage": 5}
        args = self._parse("quota")
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            result = await cmd_quota(args)
        assert result == 0
        text = out.getvalue()
        assert "Tier: Pro" in text
        assert "weekly" in text
        assert "88 credits left" in text
        assert "Extra features: ok" in text

    async def test_tasks_schedule_create_and_list(self):
        from gemini_webapi.cli import cmd_tasks_list, cmd_tasks_schedule_create
        from gemini_webapi.types import RemySchedule

        schedule = RemySchedule(
            id="sched-1",
            title="Daily",
            prompt="Summarize my day",
            status=1,
            enabled=True,
            human_schedule="Daily around 5:00 AM",
            timezone="Asia/Saigon",
        )
        client = MagicMock()
        client.close = AsyncMock()
        client.create_remy_schedule = AsyncMock(return_value=schedule)
        create_args = self._parse(
            "tasks",
            "schedule-create",
            "Daily",
            "Summarize my day",
            "--description",
            "Morning brief",
            "--schedule-spec",
            "[[5]]",
            "--timezone",
            "Asia/Saigon",
        )
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            assert await cmd_tasks_schedule_create(create_args) == 0
        assert "sched-1" in out.getvalue()
        call = client.create_remy_schedule.await_args
        assert call is not None
        assert call.kwargs["schedule_spec"] == [[5]]
        assert call.kwargs["description"] == "Morning brief"

        client.list_remy_goals = AsyncMock(return_value=[])
        list_args = self._parse("tasks", "list")
        with (
            patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            assert await cmd_tasks_list(list_args) == 0
        assert "No task goals found." in out.getvalue()


class TestCLIResearchExport(unittest.IsolatedAsyncioTestCase):
    async def test_research_get_exports_selected_format(self):
        from gemini_webapi.cli import cmd_research_get
        from gemini_webapi.types import Citation, DeepResearchDocument

        document = DeepResearchDocument(
            id="doc_1",
            title="Report title",
            content="# Report\n\nBody.",
            sources=[Citation(id=1, title="Source", url="https://example.com")],
        )
        client = MagicMock()
        client.close = AsyncMock()
        client.fetch_deep_research_document = AsyncMock(return_value=document)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = build_parser().parse_args(
                [
                    "--cookies-json",
                    "unused.json",
                    "--no-persist",
                    "research",
                    "get",
                    "c_abc",
                    "--output",
                    str(output),
                    "--format",
                    "json",
                ]
            )
            with (
                patch(
                    "gemini_webapi.cli._init_client",
                    AsyncMock(return_value=(client, {})),
                ),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                result = await cmd_research_get(args)

            assert result == 0
            assert output.exists()
            assert json.loads(output.read_text(encoding="utf-8"))["id"] == "doc_1"
            assert "Saved research result to" in out.getvalue()
            client.close.assert_awaited_once()

    async def test_research_get_infers_format_from_output_suffix(self):
        from gemini_webapi.cli import cmd_research_get
        from gemini_webapi.types import DeepResearchDocument

        document = DeepResearchDocument(
            id="doc_1",
            title="Report title",
            content="# Report\n\nBody with **bold**.",
        )
        client = MagicMock()
        client.close = AsyncMock()
        client.fetch_deep_research_document = AsyncMock(return_value=document)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = build_parser().parse_args(
                [
                    "--cookies-json",
                    "unused.json",
                    "--no-persist",
                    "research",
                    "get",
                    "c_abc",
                    "--output",
                    str(output),
                ]
            )
            with patch(
                "gemini_webapi.cli._init_client",
                AsyncMock(return_value=(client, {})),
            ):
                assert await cmd_research_get(args) == 0
            text = output.read_text(encoding="utf-8")
            assert json.loads(text)["id"] == "doc_1"


if __name__ == "__main__":
    unittest.main()
