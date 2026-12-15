"""Wire mappings for live Gemini web media/tool options.

All values below were captured from the current live web UI:

* feature mode numbers go to conversation field 50;
* image/video/music tool flags go to app-info and mode flags field 3;
* selected companion features are sent as raw feature ids in conversation
  field 56;
* normalized option messages live at conversation[1][10][7][1/2/3].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gemini_webapi.constants import Field
from gemini_webapi.types.artifact import CanvasArtifact
from gemini_webapi.types.media import (
    ImageAspectRatio,
    ImageFormat,
    ImageOptions,
    MediaTool,
    MusicDuration,
    MusicGenre,
    MusicOptions,
    MusicVocals,
    VideoAspectRatio,
    VideoFormat,
    VideoOptions,
    resolve_media_tool,
)
from gemini_webapi.utils.parsing import get_nested_value, get_rich_content_field

_TOOL_MODE: dict[MediaTool, int] = {
    MediaTool.DEEP_RESEARCH: 1,
    MediaTool.CANVAS: 2,
    MediaTool.VIDEO: 11,
    MediaTool.SEARCH: 13,
    MediaTool.IMAGE: 14,
    MediaTool.MUSIC: 21,
}

# Captured app-info / mode flag field 3 (one-byte enum) for the media tools.
_TOOL_FLAG: dict[MediaTool, int] = {
    MediaTool.DEEP_RESEARCH: 1,
    MediaTool.CANVAS: 2,
    MediaTool.IMAGE: 3,
    MediaTool.VIDEO: 4,
    MediaTool.MUSIC: 5,
}

_IMAGE_ASPECT_FEATURE: dict[ImageAspectRatio, int] = {
    ImageAspectRatio.SQUARE: 61,
    ImageAspectRatio.PORTRAIT: 59,
    ImageAspectRatio.TALL: 60,
    ImageAspectRatio.WIDE: 62,
    ImageAspectRatio.LANDSCAPE: 63,
}
_IMAGE_FORMAT_FEATURE: dict[ImageFormat, int] = {
    ImageFormat.GIF: 64,
    ImageFormat.IMAGE: 65,
}
_IMAGE_FORMAT_FIELD: dict[ImageFormat, int] = {
    ImageFormat.GIF: 1,
    ImageFormat.IMAGE: 2,
}

_VIDEO_ASPECT_FEATURE: dict[VideoAspectRatio, int] = {
    VideoAspectRatio.LANDSCAPE: 16,
    VideoAspectRatio.PORTRAIT: 17,
}
_VIDEO_ASPECT_FIELD: dict[VideoAspectRatio, int] = {
    VideoAspectRatio.LANDSCAPE: 1,
    VideoAspectRatio.PORTRAIT: 2,
}
_VIDEO_FORMAT_FEATURE: dict[VideoFormat, int] = {
    VideoFormat.GIF: 66,
    VideoFormat.VIDEO: 67,
}
_VIDEO_FORMAT_FIELD: dict[VideoFormat, int] = {
    VideoFormat.GIF: 1,
    VideoFormat.VIDEO: 2,
}

_MUSIC_DURATION_FEATURE: dict[MusicDuration, int] = {
    MusicDuration.SHORT: 42,
    MusicDuration.STANDARD: 43,
}
_MUSIC_DURATION_FIELD: dict[MusicDuration, int] = {
    MusicDuration.SHORT: 4,
    MusicDuration.STANDARD: 5,
}
_MUSIC_VOCAL_FEATURE: dict[MusicVocals, int] = {
    MusicVocals.INSTRUMENTAL: 26,
    MusicVocals.LYRICS: 27,
    MusicVocals.CUSTOM: 69,
}
_MUSIC_VOCAL_FIELD: dict[MusicVocals, int] = {
    MusicVocals.INSTRUMENTAL: 1,
    MusicVocals.LYRICS: 2,
    MusicVocals.CUSTOM: 3,
}
_MUSIC_GENRE_FEATURE: dict[MusicGenre, int] = {
    MusicGenre.POP: 44,
    MusicGenre.HIP_HOP: 45,
    MusicGenre.ROCK: 46,
    MusicGenre.KPOP: 40,
    MusicGenre.LATIN: 55,
    MusicGenre.ELECTRONIC: 47,
    MusicGenre.RNB: 48,
    MusicGenre.COUNTRY: 49,
    MusicGenre.AFROBEAT: 56,
    MusicGenre.REGGAE: 57,
    MusicGenre.JAZZ_BLUES: 50,
    MusicGenre.CLASSICAL: 52,
    MusicGenre.FOLK: 54,
    MusicGenre.LOFI: 51,
    MusicGenre.ACOUSTIC: 53,
    MusicGenre.CINEMATIC: 36,
    MusicGenre.AMBIENT: 68,
}
# Genres from the older 13-entry group also normalize into xIe field 3.
_MUSIC_GENRE_FIELD3: dict[MusicGenre, int] = {
    MusicGenre.KPOP: 13,
    MusicGenre.CINEMATIC: 9,
}


@dataclass(slots=True)
class ResolvedMediaSelection:
    """A validated single tool selection plus its live wire fields."""

    tool: MediaTool
    options: ImageOptions | VideoOptions | MusicOptions | None = None
    mode: int = 0
    flag: int | None = None
    feature_ids: list[int] = field(default_factory=list)
    option_fields: dict[int, dict[int, Any]] = field(default_factory=dict)
    prompt_in_meta: bool = False

    @property
    def feature_bytes(self) -> bytes:
        return bytes(self.feature_ids)


def _coerce_options(value: Any, cls: type[Any], name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls.model_validate(dict(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        raise ValueError(
            f"`{name}` must be a single option mapping or {cls.__name__}, not a sequence: {value!r}"
        )
    raise TypeError(
        f"`{name}` must be a mapping, {cls.__name__}, or None; got {type(value).__name__}"
    )


def resolve_media_selection(
    tool: MediaTool | str | Sequence[MediaTool | str] | None,
    *,
    image_options: ImageOptions | Mapping[str, Any] | None = None,
    video_options: VideoOptions | Mapping[str, Any] | None = None,
    music_options: MusicOptions | Mapping[str, Any] | None = None,
) -> ResolvedMediaSelection | None:
    """Validate mutually exclusive tools/options and build live wire fields."""
    selected = resolve_media_tool(tool)

    image_opts = _coerce_options(image_options, ImageOptions, "image_options")
    video_opts = _coerce_options(video_options, VideoOptions, "video_options")
    music_opts = _coerce_options(music_options, MusicOptions, "music_options")
    provided = [
        name
        for name, value in (
            ("image_options", image_opts),
            ("video_options", video_opts),
            ("music_options", music_opts),
        )
        if value is not None
    ]
    if len(provided) > 1:
        raise ValueError(
            "Only one tool's options can be selected at a time: " + ", ".join(provided)
        )
    if selected is None:
        if provided:
            raise ValueError(f"`{provided[0]}` requires `tool` to be selected")
        return None
    if selected != MediaTool.IMAGE and image_opts is not None:
        raise ValueError("`image_options` can only be used with tool='image'")
    if selected != MediaTool.VIDEO and video_opts is not None:
        raise ValueError("`video_options` can only be used with tool='video'")
    if selected != MediaTool.MUSIC and music_opts is not None:
        raise ValueError("`music_options` can only be used with tool='music'")

    selection = ResolvedMediaSelection(
        tool=selected,
        mode=_TOOL_MODE[selected],
        flag=_TOOL_FLAG.get(selected),
    )

    if selected == MediaTool.IMAGE:
        opts = image_opts or ImageOptions()
        selection.options = opts
        t4d: dict[int, Any] = {}
        if opts.aspect_ratio is not None:
            t4d[2] = str(opts.aspect_ratio)
            selection.feature_ids.append(_IMAGE_ASPECT_FEATURE[opts.aspect_ratio])
        if opts.format is not None:
            t4d[3] = _IMAGE_FORMAT_FIELD[opts.format]
            selection.feature_ids.append(_IMAGE_FORMAT_FEATURE[opts.format])
        if t4d:
            selection.option_fields[2] = t4d
        selection.prompt_in_meta = bool(t4d)

    elif selected == MediaTool.VIDEO:
        opts = video_opts or VideoOptions()
        selection.options = opts
        aspect = opts.aspect_ratio or VideoAspectRatio.LANDSCAPE
        h6d: dict[int, Any] = {4: _VIDEO_ASPECT_FIELD[aspect]}
        selection.feature_ids.append(_VIDEO_ASPECT_FEATURE[aspect])
        if opts.format is not None:
            h6d[5] = _VIDEO_FORMAT_FIELD[opts.format]
            selection.feature_ids.append(_VIDEO_FORMAT_FEATURE[opts.format])
        selection.option_fields[1] = h6d

    elif selected == MediaTool.MUSIC:
        opts = music_opts or MusicOptions()
        selection.options = opts
        xie: dict[int, Any] = {}
        if opts.duration is not None:
            xie[1] = _MUSIC_DURATION_FIELD[opts.duration]
            selection.feature_ids.append(_MUSIC_DURATION_FEATURE[opts.duration])
        if opts.vocals is not None:
            xie[2] = _MUSIC_VOCAL_FIELD[opts.vocals]
            selection.feature_ids.append(_MUSIC_VOCAL_FEATURE[opts.vocals])
        if opts.genre is not None:
            selection.feature_ids.append(_MUSIC_GENRE_FEATURE[opts.genre])
            if field3 := _MUSIC_GENRE_FIELD3.get(opts.genre):
                xie[3] = field3
        if xie:
            selection.option_fields[3] = xie

    return selection


def extract_canvas_artifacts(candidate_data: Any) -> list[CanvasArtifact]:
    """Extract live Canvas file artifacts from candidate rich-content field 57."""
    raw = get_rich_content_field(candidate_data, Field.RESEARCH_PLAN_ALT)
    if not isinstance(raw, list) or not raw:
        return []
    artifacts: list[CanvasArtifact] = []
    for item in raw:
        if not isinstance(item, list) or len(item) < 2:
            continue
        url = get_nested_value(item, [0, 0])
        filename = get_nested_value(item, [1])
        if not isinstance(url, str) or not url:
            continue
        if not isinstance(filename, str) or not filename:
            continue
        title = get_nested_value(item, [3], "")
        artifacts.append(
            CanvasArtifact(
                url=url,
                filename=filename,
                title=title if isinstance(title, str) else "",
            )
        )
    return artifacts
