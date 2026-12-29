"""Offline tests for generated video/media download polling."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession
from curl_cffi.requests.exceptions import HTTPError

from gemini_webapi import GeminiClient
from gemini_webapi.exceptions import APIError
from gemini_webapi.types import Candidate, ModelOutput
from gemini_webapi.types.image import GeneratedImage
from gemini_webapi.types.video import GeneratedVideo


class _FakeResponse:
    def __init__(self, status_code=200, content_type="text/plain", text="", content=b""):
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self.text = text
        self.content = content
        self.reason = "OK" if status_code == 200 else "Error"


class TestGeneratedImageDownload(unittest.IsolatedAsyncioTestCase):
    async def test_follows_cdn_pointers_for_preview(self):
        client_ref = MagicMock()
        client_ref.authuser = 2
        image = GeneratedImage(
            url="https://lh3.googleusercontent.com/gg-dl/abc",
            client_ref=client_ref,
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[
                _FakeResponse(text="https://work.fife.test/pointer1"),
                _FakeResponse(text="https://lh3.test/pointer2"),
                _FakeResponse(content_type="image/png", content=b"png-bytes"),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "preview", False, full_size=False
            )
            assert Path(result) == (Path(directory) / "preview.png").resolve()
            assert Path(result).read_bytes() == b"png-bytes"
        urls = [call.args[0] for call in session.get.await_args_list]
        assert urls == [
            "https://lh3.googleusercontent.com/gg-dl/abc=s1024-rw?authuser=2&alr=yes",
            "https://work.fife.test/pointer1",
            "https://lh3.test/pointer2",
        ]
        assert image.url == "https://lh3.googleusercontent.com/gg-dl/abc"

    async def test_full_size_uses_rpc_url_and_d_i_chain(self):
        client_ref = MagicMock()
        client_ref.authuser = 2
        client_ref._get_full_size_image = AsyncMock(return_value="https://lh3.test/original")
        image = GeneratedImage(
            url="https://lh3.googleusercontent.com/gg-dl/abc",
            client_ref=client_ref,
            cid="c_1",
            rid="r_1",
            rcid="rc_1",
            image_id="http://googleusercontent.com/image_generation_content/0_1171",
            raw_generation_data=[],
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[
                _FakeResponse(text="https://work.fife.test/pointer"),
                _FakeResponse(content_type="image/png", content=b"full-png"),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "full.png", False, full_size=True
            )
            assert Path(result).read_bytes() == b"full-png"
        assert session.get.await_args_list[0].args[0] == (
            "https://lh3.test/original=d-I?authuser=2&alr=yes"
        )

    async def test_full_size_falls_back_to_2k_cdn_when_rpc_fails(self):
        client_ref = MagicMock()
        client_ref.authuser = 0
        client_ref._get_full_size_image = AsyncMock(side_effect=RuntimeError("rpc failed"))
        image = GeneratedImage(
            url="https://lh3.googleusercontent.com/gg-dl/abc",
            client_ref=client_ref,
            cid="c_1",
            rid="r_1",
            rcid="rc_1",
            image_id="img",
            raw_generation_data=[],
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[_FakeResponse(content_type="image/png", content=b"fallback")]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "full.png", False, full_size=True
            )
            assert Path(result).read_bytes() == b"fallback"
        url = session.get.await_args_list[0].args[0]
        assert url == "https://lh3.googleusercontent.com/gg-dl/abc=s2048-rw?alr=yes"

    async def test_preview_uses_generated_width_for_2k_output(self):
        image = GeneratedImage(
            url="https://lh3.googleusercontent.com/gg-dl/abc",
            raw_generation_data=[
                [
                    None,
                    None,
                    None,
                    [
                        None,
                        1,
                        "f.png",
                        "https://img",
                        None,
                        "tok",
                        None,
                        None,
                        None,
                        [1, 2],
                        None,
                        "image/png",
                        None,
                        None,
                        None,
                        [2048, 2048, 1],
                    ],
                ]
            ],
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[_FakeResponse(content_type="image/webp", content=b"webp-bytes")]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "preview", False, full_size=False
            )
            assert Path(result).read_bytes() == b"webp-bytes"
        assert session.get.await_args_list[0].args[0].endswith("=s2048-rw?alr=yes")

    async def test_preview_uses_generated_height_for_portrait_2k_output(self):
        image = GeneratedImage(
            url="https://lh3.googleusercontent.com/gg-dl/abc",
            raw_generation_data=[
                [
                    None,
                    None,
                    None,
                    [
                        None,
                        1,
                        "f.png",
                        "https://img",
                        None,
                        "tok",
                        None,
                        None,
                        None,
                        [1, 2],
                        None,
                        "image/png",
                        None,
                        None,
                        None,
                        [1536, 2048, 1],
                    ],
                ]
            ],
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[_FakeResponse(content_type="image/webp", content=b"portrait")]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "preview", False, full_size=False
            )
            assert Path(result).read_bytes() == b"portrait"
        assert session.get.await_args_list[0].args[0].endswith("=s2048-rw?alr=yes")

    async def test_preview_accepts_missing_content_type_for_image_binary(self):
        image = GeneratedImage(url="https://lh3.googleusercontent.com/gg-dl/abc")
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[_FakeResponse(content_type="", content=b"binary-bytes")]
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await image._perform_save(
                session, Path(directory), "preview.png", False, full_size=False
            )
            assert Path(result).read_bytes() == b"binary-bytes"

    async def test_disk_write_error_is_not_retried_as_fetch_failure(self):
        image = GeneratedImage(url="https://lh3.googleusercontent.com/gg-dl/abc")
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            side_effect=[_FakeResponse(content_type="image/png", content=b"bytes")]
        )
        raised: OSError | None = None
        with tempfile.TemporaryDirectory() as directory:
            try:
                with patch.object(image, "_store_response", side_effect=OSError("disk full")):
                    await image._perform_save(
                        session, Path(directory), "preview.png", False, full_size=False
                    )
            except OSError as exc:
                raised = exc
        assert raised is not None
        assert session.get.await_count == 1

    async def test_failed_preview_raises_without_legacy_rj_fallback(self):
        client_ref = MagicMock()
        client_ref.authuser = 2
        original_url = "https://lh3.googleusercontent.com/gg-dl/abc"
        image = GeneratedImage(url=original_url, client_ref=client_ref)
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            return_value=_FakeResponse(status_code=403, content_type="text/html", text="forbidden")
        )
        raised: HTTPError | None = None
        with tempfile.TemporaryDirectory() as directory:
            try:
                await image._perform_save(
                    session, Path(directory), "preview", False, full_size=False
                )
            except HTTPError as exc:
                raised = exc
        assert raised is not None
        assert session.get.await_count == 1
        requested_url = session.get.await_args_list[0].args[0]
        assert requested_url == f"{original_url}=s1024-rw?authuser=2&alr=yes"
        assert "rj" not in requested_url
        assert image.url == original_url

    async def test_failed_full_size_raises_without_legacy_rj_fallback(self):
        client_ref = MagicMock()
        client_ref.authuser = 0
        client_ref._get_full_size_image = AsyncMock(return_value=None)
        original_url = "https://lh3.googleusercontent.com/gg-dl/abc"
        image = GeneratedImage(url=original_url, client_ref=client_ref)
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(
            return_value=_FakeResponse(status_code=403, content_type="text/html", text="forbidden")
        )
        raised: HTTPError | None = None
        with tempfile.TemporaryDirectory() as directory:
            try:
                await image._perform_save(session, Path(directory), "full", False, full_size=True)
            except HTTPError as exc:
                raised = exc
        assert raised is not None
        assert session.get.await_count == 1
        requested_url = session.get.await_args_list[0].args[0]
        assert requested_url == f"{original_url}=s2048-rw?alr=yes"
        assert "rj" not in requested_url
        assert image.url == original_url


class TestEditImageFallback(unittest.IsolatedAsyncioTestCase):
    def _edit_response(
        self, *, url: str | None = "https://lh3.googleusercontent.com/edited"
    ) -> MagicMock:
        image_data = [
            None,
            None,
            None,
            [
                None,
                1,
                "edited.png",
                url,
                None,
                "token",
                None,
                None,
                None,
                [1798530024, 904837452],
                None,
                "image/png",
                None,
                None,
                None,
                [1024, 1024, 454194],
            ],
        ]
        data = [
            [[image_data, None, None, [24, "edit prompt"]]],
            None,
            None,
            "r_new",
            "im_new",
            None,
            None,
            "rc_new",
            "c_new",
        ]
        response = MagicMock()
        response.text = json.dumps([["wrb.fr", "D3d6bb", json.dumps(data)]])
        return response

    def _source_image(self) -> GeneratedImage:
        return GeneratedImage(
            url="https://lh3.googleusercontent.com/original",
            cid="c_old",
            rid="r_old",
            rcid="rc_old",
            image_id="http://googleusercontent.com/image_generation_content/0",
        )

    async def test_falls_back_to_rpc_image_when_history_has_no_image(self):
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=self._edit_response())
        client.read_chat = AsyncMock(return_value=None)

        result = await client.edit_image("Change color to blue", self._source_image())

        assert result.metadata == ["c_new", "r_new"]
        candidate = result.candidates[0]
        assert candidate.completion_status is None
        assert len(candidate.generated_images) == 1
        edited = candidate.generated_images[0]
        assert edited.url == "https://lh3.googleusercontent.com/edited"
        assert edited.alt == "edited.png"
        assert edited.cid == "c_new"
        assert edited.rid == "r_new"
        assert edited.rcid == "rc_new"
        assert edited.raw_generation_data is not None

    async def test_history_with_stale_old_image_falls_back_to_rpc_image(self):
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=self._edit_response())
        old_image = self._source_image()
        old_output = ModelOutput(
            metadata=["c_old", "r_old"],
            candidates=[Candidate(rcid="rc_old", text="", generated_images=[old_image])],
        )
        client.read_chat = AsyncMock(
            return_value=SimpleNamespace(
                turns=[SimpleNamespace(role="model", model_output=old_output)]
            )
        )

        result = await client.edit_image("Change color to blue", self._source_image())

        assert result.metadata == ["c_new", "r_new"]
        edited = result.candidates[0].generated_images[0]
        assert edited.url == "https://lh3.googleusercontent.com/edited"
        assert edited.url != old_image.url

    async def test_history_with_matching_ids_but_stale_url_falls_back_to_rpc_image(self):
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=self._edit_response())
        stale_image = GeneratedImage(
            url="https://lh3.googleusercontent.com/stale-same-turn",
            cid="c_new",
            rid="r_new",
            rcid="rc_new",
        )
        stale_output = ModelOutput(
            metadata=["c_new", "r_new"],
            candidates=[
                Candidate(
                    rcid="rc_new",
                    text="",
                    generated_images=[stale_image],
                    completion_status=2,
                )
            ],
        )
        client.read_chat = AsyncMock(
            return_value=SimpleNamespace(
                turns=[SimpleNamespace(role="model", model_output=stale_output)]
            )
        )

        result = await client.edit_image("Change color to blue", self._source_image())

        edited = result.candidates[0].generated_images[0]
        assert edited.url == "https://lh3.googleusercontent.com/edited"
        assert result.completion_status is None

    async def test_history_with_matching_edited_image_returns_history_output(self):
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=self._edit_response())
        edited = GeneratedImage(
            url="https://lh3.googleusercontent.com/edited",
            cid="c_new",
            rid="r_new",
            rcid="rc_new",
        )
        history_output = ModelOutput(
            metadata=["c_new", "r_new"],
            candidates=[
                Candidate(
                    rcid="rc_new",
                    text="",
                    generated_images=[edited],
                    completion_status=2,
                )
            ],
        )
        client.read_chat = AsyncMock(
            return_value=SimpleNamespace(
                turns=[SimpleNamespace(role="model", model_output=history_output)]
            )
        )

        result = await client.edit_image("Change color to blue", self._source_image())

        assert result is history_output
        assert result.completion_status == 2

    async def test_accepts_alternate_nested_edit_image_response_shape(self):
        image_data = [
            None,
            None,
            None,
            [
                None,
                1,
                "edited.png",
                "https://lh3.googleusercontent.com/alt-edited",
                None,
                "token",
            ],
        ]
        data = [
            [[[image_data]]],
            None,
            None,
            "r_new",
            "im_new",
            None,
            None,
            "rc_new",
            "c_new",
        ]
        response = MagicMock()
        response.text = json.dumps([["wrb.fr", "D3d6bb", json.dumps(data)]])
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=response)
        client.read_chat = AsyncMock(return_value=None)

        result = await client.edit_image("Change color to blue", self._source_image())

        edited = result.candidates[0].generated_images[0]
        assert edited.url == "https://lh3.googleusercontent.com/alt-edited"
        assert edited.alt == "edited.png"

    async def test_raises_when_edit_response_has_no_image_url(self):
        client = GeminiClient()
        client._batch_execute = AsyncMock(return_value=self._edit_response(url=None))
        client.read_chat = AsyncMock(return_value=None)

        raised = False
        try:
            await client.edit_image("Change color to blue", self._source_image())
        except APIError:
            raised = True
        assert raised


class TestGeneratedVideoDownload(unittest.IsolatedAsyncioTestCase):
    async def test_polls_206_until_ready(self):
        pending = MagicMock()
        pending.status_code = 206
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"video-bytes"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[pending, ready])

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gemini_webapi.types.video.asyncio.sleep", AsyncMock()) as sleep,
        ):
            result = await GeneratedVideo(url="https://example.test/video").save(
                path=directory,
                filename="clip.mp4",
                client=session,
            )

            saved = Path(str(result["video"]))
            assert saved.read_bytes() == b"video-bytes"
            assert saved == (Path(directory) / "clip.mp4").resolve()
            assert session.get.await_count == 2
            sleep.assert_awaited_once_with(8.0)

    async def test_follows_text_plain_pointer_to_download_url(self):
        pointer = MagicMock()
        pointer.status_code = 200
        pointer.headers = {"content-type": "text/plain; charset=utf-8"}
        pointer.text = " https://cdn.example.test/video.mp4 "
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"final-video"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[pointer, ready])

        with tempfile.TemporaryDirectory() as directory:
            result = await GeneratedVideo(url="https://example.test/video?foo=bar").save(
                path=directory,
                filename="clip.mp4",
                client=session,
            )

            assert Path(str(result["video"])).read_bytes() == b"final-video"
            assert [call.args[0] for call in session.get.await_args_list] == [
                "https://example.test/video?foo=bar&alr=yes",
                "https://cdn.example.test/video.mp4",
            ]

    async def test_retries_transient_download_error(self):
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"video-after-error"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[HTTPError("temporary failure"), ready])

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gemini_webapi.types.video.asyncio.sleep", AsyncMock()) as sleep,
        ):
            result = await GeneratedVideo(url="https://example.test/video").save(
                path=directory,
                filename="clip.mp4",
                client=session,
            )

            saved = Path(str(result["video"]))
            assert saved.read_bytes() == b"video-after-error"
            assert session.get.await_count == 2
            sleep.assert_awaited_once_with(8.0)

    async def test_generated_video_scopes_authuser_on_video_and_thumbnail(self):
        thumb = MagicMock()
        thumb.status_code = 200
        thumb.headers = {"content-type": "image/jpeg"}
        thumb.content = b"thumb"
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"video"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[thumb, ready])

        with tempfile.TemporaryDirectory() as directory:
            video = GeneratedVideo(
                url="https://example.test/video",
                thumbnail="https://example.test/thumb.jpg",
                client_ref=SimpleNamespace(authuser=2),
            )
            await video.save(path=directory, filename="clip.mp4", client=session)

        assert [call.args[0] for call in session.get.await_args_list] == [
            "https://example.test/thumb.jpg?authuser=2",
            "https://example.test/video?authuser=2&alr=yes",
        ]

    async def test_generated_gif_scopes_authuser(self):
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "image/gif"}
        ready.content = b"gif"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=ready)
        from gemini_webapi.types.image import GeneratedGif

        with tempfile.TemporaryDirectory() as directory:
            gif = GeneratedGif(
                url="https://example.test/animated.gif",
                client_ref=SimpleNamespace(authuser=2),
            )
            await gif.save(path=directory, filename="anim.gif", client=session)

        assert session.get.await_args is not None
        assert session.get.await_args.args[0] == ("https://example.test/animated.gif?authuser=2")

    async def test_polling_stops_after_max_attempts(self):
        pending = MagicMock()
        pending.status_code = 206
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=pending)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gemini_webapi.types.video._MEDIA_POLL_MAX_ATTEMPTS", 2),
            patch("gemini_webapi.types.video.asyncio.sleep", AsyncMock()) as sleep,
        ):
            raised: HTTPError | None = None
            try:
                await GeneratedVideo(url="https://example.test/video").save(
                    path=directory,
                    filename="clip.mp4",
                    client=session,
                )
            except HTTPError as exc:
                raised = exc

            assert raised is not None
            assert session.get.await_count == 2
            sleep.assert_awaited_once_with(8.0)
