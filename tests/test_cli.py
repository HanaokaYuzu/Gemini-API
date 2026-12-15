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


if __name__ == "__main__":
    unittest.main()
