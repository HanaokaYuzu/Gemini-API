"""Offline tests for live media/tool option validation and payloads."""

import asyncio
import inspect
import unittest
from contextlib import contextmanager
from typing import Any, cast

from curl_cffi.requests import AsyncSession
from pydantic import ValidationError

from gemini_webapi import GeminiClient
from gemini_webapi.types import (
    AvailableModel,
    CanvasArtifact,
    GeneratedGif,
    ImageFormat,
    ImageOptions,
    MediaTool,
    MusicDuration,
    MusicGenre,
    MusicOptions,
    MusicVocals,
    VideoFormat,
    VideoOptions,
)
from gemini_webapi.utils.media_tools import (
    extract_canvas_artifacts,
    resolve_media_selection,
)
from gemini_webapi.utils.process_session import (
    ProcessSessionClient,
    _rich_content_to_jspb,
)
from gemini_webapi.utils.protobuf import (
    encode_message,
    get_path,
    get_string,
    parse_message,
)


@contextmanager
def _raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def _model() -> AvailableModel:
    return AvailableModel(
        model_id="8c46e95b1a07cecc",
        model_name="gemini-tu-dong",
        display_name="Tự động",
        description="",
        capacity=2,
        model_number=6,
    )


def _session() -> ProcessSessionClient:
    return ProcessSessionClient(
        client=cast(AsyncSession, GeminiClient().client or object()),
        language="vi",
        build_label="boq_gemini-web-uiserver_20261214.04_p0",
        server_token="",
        api_key="",
        timezone="Asia/Saigon",
    )


def _conversation(
    prompt: str = "prompt",
    *,
    tool=None,
    image_options=None,
    video_options=None,
    music_options=None,
):
    selection = resolve_media_selection(
        tool,
        image_options=image_options,
        video_options=video_options,
        music_options=music_options,
    )
    payload = _session()._context_payload(
        _model(),
        None,
        False,
        None,
        prompt=prompt,
        media_selection=selection,
    )
    message = parse_message(payload)
    conversation = get_path(message, [1, 8, 5, 1])
    app_flags = get_path(message, [1, 1, 5])
    return message, conversation, app_flags


class TestMediaToolValidation(unittest.TestCase):
    def test_only_one_tool_can_be_selected(self):
        with _raises(ValueError):
            resolve_media_selection(["image", "video"])
        with _raises(ValueError):
            resolve_media_selection([])
        selection = resolve_media_selection(["image"])
        assert selection is not None
        assert selection.tool is MediaTool.IMAGE

    def test_option_groups_only_accept_one_value(self):
        with _raises(ValidationError):
            ImageOptions(aspect_ratio=cast(Any, ["16:9", "1:1"]))
        with _raises(ValidationError):
            VideoOptions(format=cast(Any, ["video", "gif"]))
        with _raises(ValidationError):
            MusicOptions(genre=cast(Any, ["pop", "rock"]))
        options = ImageOptions(aspect_ratio=cast(Any, ["16:9"]))
        assert options.aspect_ratio is not None
        assert str(options.aspect_ratio) == "16:9"

    def test_conflicting_tool_options_raise(self):
        with _raises(ValueError):
            resolve_media_selection("image", image_options={}, video_options={})
        with _raises(ValueError):
            resolve_media_selection("image", video_options={})
        with _raises(ValueError):
            resolve_media_selection(None, image_options={})
        with _raises(ValueError):
            resolve_media_selection("deep_research", image_options={})
        selection = resolve_media_selection("deep_research")
        assert selection is not None
        assert selection.tool is MediaTool.DEEP_RESEARCH
        assert selection.mode == 1
        assert selection.flag == 1

    def test_generate_content_validates_tool_arguments_before_network(self):
        client = GeminiClient()
        with _raises(ValueError):
            asyncio.run(client.generate_content("hi", tool=["image", "music"]))
        with _raises(ValueError):
            asyncio.run(
                client.generate_content(
                    "hi",
                    tool="image",
                    image_options={"aspect_ratio": ["16:9", "1:1"]},
                )
            )

    def test_duplicate_compatibility_arguments_are_removed(self):
        for method in (
            GeminiClient.generate_content,
            GeminiClient.generate_content_stream,
        ):
            params = inspect.signature(method).parameters
            assert "skills" in params
            assert "skill" not in params
            assert "deep_research" not in params
        assert not hasattr(AvailableModel, "from_dict")
        assert not hasattr(AvailableModel, "model_header")


class TestMediaToolPayload(unittest.TestCase):
    def test_image_value_and_default_payloads(self):
        _, conv, app_flags = _conversation(
            "A red apple",
            tool="image",
            image_options={"aspect_ratio": "16:9", "format": "gif"},
        )
        assert conv[50] == 14
        assert app_flags[3] == b"\x03"
        f23 = parse_message(conv[23])
        assert parse_message(f23[8])[3] == b"\x03"
        meta = parse_message(conv[1])
        assert get_string(meta, [1]) == "A red apple"
        options = get_path(meta, [10, 7])
        assert parse_message(options[2]) == {2: b"16:9", 3: 1}
        assert options[11] == 2
        assert conv[55] == b""
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([63, 64])

        _, default_conv, _ = _conversation("A red apple", tool="image")
        default_meta = parse_message(default_conv[1])
        default_opts = get_path(default_meta, [10, 7])
        assert set(default_opts) == {11}
        assert default_opts[11] == 2
        assert default_conv[55] == b""
        assert default_conv[56] == b""

    def test_image_format_only_fields(self):
        _, conv, _ = _conversation(
            "A cup",
            tool="image",
            image_options={"format": ImageFormat.IMAGE},
        )
        meta = parse_message(conv[1])
        t4d = get_path(meta, [10, 7, 2])
        assert t4d == {3: 2}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([65])

    def test_video_default_and_explicit_options(self):
        _, default_conv, app_flags = _conversation("Clip", tool="video")
        assert default_conv[50] == 11
        assert app_flags[3] == b"\x04"
        meta = parse_message(default_conv[1])
        options = get_path(meta, [10, 7])
        h6d = parse_message(options[1])
        assert h6d == {4: 1}
        assert options[11] == 3
        assert default_conv[55] == b""
        f56 = parse_message(default_conv[56])
        assert f56[1] == bytes([16])

        _, conv, _ = _conversation(
            "Clip",
            tool="video",
            video_options={"aspect_ratio": "9:16", "format": VideoFormat.GIF},
        )
        meta = parse_message(conv[1])
        h6d = get_path(meta, [10, 7, 1])
        assert h6d == {4: 2, 5: 1}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([17, 66])

    def test_music_options_and_default(self):
        _, default_conv, app_flags = _conversation("Song", tool="music")
        assert default_conv[50] == 21
        assert app_flags[3] == b"\x05"
        meta = parse_message(default_conv[1])
        default_options = get_path(meta, [10, 7])
        assert set(default_options) == {11}
        assert default_options[11] == 3
        assert default_conv[55] == b""
        assert default_conv[56] == b""

        _, conv, _ = _conversation(
            "Song",
            tool="music",
            music_options={
                "duration": MusicDuration.SHORT,
                "vocals": MusicVocals.INSTRUMENTAL,
                "genre": MusicGenre.POP,
            },
        )
        meta = parse_message(conv[1])
        xie = get_path(meta, [10, 7, 3])
        assert xie == {1: 4, 2: 1}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([42, 26, 44])

        _, conv, _ = _conversation(
            "Song",
            tool="music",
            music_options={
                "duration": "standard",
                "vocals": "lyrics",
                "genre": "kpop",
            },
        )
        meta = parse_message(conv[1])
        xie = get_path(meta, [10, 7, 3])
        assert xie == {1: 5, 2: 2, 3: 13}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([43, 27, 40])

    def test_canvas_and_search_modes(self):
        _, conv, app_flags = _conversation("Page", tool="canvas")
        assert conv[50] == 2
        assert app_flags[3] == b"\x02"
        f23 = parse_message(conv[23])
        assert parse_message(f23[8])[3] == b"\x02"
        assert 56 not in conv

        _, conv, app_flags = _conversation("Query", tool="search")
        assert conv[50] == 13
        assert 3 not in app_flags
        assert 56 not in conv


class TestMediaOutputs(unittest.TestCase):
    def test_gif_url_from_reply_text_becomes_generated_gif(self):
        candidate = [
            "rc_1",
            ["Your GIF is ready!\n\nhttp://googleusercontent.com/generated_animated_image/123"],
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_1", "r_1", "rc_1")
        images = parsed[3]
        assert len(images) == 1
        assert isinstance(images[0], GeneratedGif)
        assert images[0].url == "http://googleusercontent.com/generated_animated_image/123"

    def test_canvas_artifact_from_rich_field_57(self):
        candidate = [
            "rc_1",
            ["Canvas text"],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            [
                {
                    "57": [
                        [
                            ["http://googleusercontent.com/immersive_entry_chip/0"],
                            "c_123_index.html",
                            None,
                            "Hello Button Page",
                            None,
                            [1797316606, 392962041],
                            None,
                            2,
                        ]
                    ]
                }
            ],
        ]
        artifacts = extract_canvas_artifacts(candidate)
        assert artifacts == [
            CanvasArtifact(
                url="http://googleusercontent.com/immersive_entry_chip/0",
                filename="c_123_index.html",
                title="Hello Button Page",
            )
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_123", "r_1", "rc_1")
        assert parsed[7] == artifacts

    def test_canvas_artifact_from_process_session_proto_field(self):
        artifact_proto = encode_message(
            {
                1: encode_message({1: "http://googleusercontent.com/immersive_entry_chip/0"}),
                2: "c_123_index.html",
                4: "Hello Button Page",
                6: encode_message({1: 1797316606, 2: 392962041}),
                8: 2,
            }
        )
        rich = _rich_content_to_jspb({57: artifact_proto})
        candidate: list[Any] = [None] * 12 + [rich]
        candidate[0] = "rc_1"
        candidate[1] = ["Canvas text"]
        artifacts = extract_canvas_artifacts(candidate)
        assert artifacts == [
            CanvasArtifact(
                url="http://googleusercontent.com/immersive_entry_chip/0",
                filename="c_123_index.html",
                title="Hello Button Page",
            )
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_123", "r_1", "rc_1")
        assert parsed[7] == artifacts


if __name__ == "__main__":
    unittest.main()
