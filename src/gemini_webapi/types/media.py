"""Tool and media-generation option models for the live Gemini web UI.

The web frontend lets the user enable one tool at a time from the input
companion menu:

* ``image`` (mode 14)
* ``video`` (mode 11)
* ``music`` (mode 21)
* ``canvas`` (mode 2)
* ``search`` (mode 13)
* ``deep_research`` (mode 1)

Image/video/music expose single-select companion options.  The models here
validate those single-select rules before the request is built.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class MediaTool(StrEnum):
    """One live input-companion tool."""

    IMAGE = "image"
    VIDEO = "video"
    MUSIC = "music"
    CANVAS = "canvas"
    SEARCH = "search"
    DEEP_RESEARCH = "deep_research"


class ImageAspectRatio(StrEnum):
    """Aspect ratios offered by the live image-creation companion."""

    SQUARE = "1:1"
    PORTRAIT = "9:16"
    TALL = "3:4"
    WIDE = "4:3"
    LANDSCAPE = "16:9"


class ImageFormat(StrEnum):
    """Output formats offered by the live image-creation companion."""

    IMAGE = "image"
    GIF = "gif"


class VideoAspectRatio(StrEnum):
    """Aspect ratios offered by the live video-creation companion."""

    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"


class VideoFormat(StrEnum):
    """Output formats offered by the live video-creation companion."""

    VIDEO = "video"
    GIF = "gif"


class MusicDuration(StrEnum):
    """Duration options offered by the live music companion."""

    SHORT = "short"
    STANDARD = "standard"


class MusicVocals(StrEnum):
    """Vocal options offered by the live music companion."""

    CUSTOM = "custom"
    LYRICS = "lyrics"
    INSTRUMENTAL = "instrumental"


class MusicGenre(StrEnum):
    """Genres offered by the live music companion."""

    POP = "pop"
    HIP_HOP = "hip_hop"
    ROCK = "rock"
    KPOP = "kpop"
    LATIN = "latin"
    ELECTRONIC = "electronic"
    RNB = "rnb"
    COUNTRY = "country"
    AFROBEAT = "afrobeat"
    REGGAE = "reggae"
    JAZZ_BLUES = "jazz_blues"
    CLASSICAL = "classical"
    FOLK = "folk"
    LOFI = "lofi"
    ACOUSTIC = "acoustic"
    CINEMATIC = "cinematic"
    AMBIENT = "ambient"


def _single_choice(value: Any, field_name: str) -> Any:
    """Unwrap a one-item sequence; reject empty or multi-item selections."""
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if len(items) != 1:
            raise ValueError(
                f"`{field_name}` accepts exactly one option, got {len(items)}: {items!r}"
            )
        return items[0]
    return value


class _MediaOptions(BaseModel):
    """Base model enforcing live single-select option semantics."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _validate_single_select(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {key: _single_choice(value, key) for key, value in data.items()}


class ImageOptions(_MediaOptions):
    """Options for ``MediaTool.IMAGE``.

    If omitted, the live frontend sends no option fields and the server uses
    its defaults: ``1:1`` aspect ratio and a normal image output.
    """

    aspect_ratio: ImageAspectRatio | None = None
    format: ImageFormat | None = None


class VideoOptions(_MediaOptions):
    """Options for ``MediaTool.VIDEO``.

    If omitted, the live frontend sends the default landscape ``16:9``
    aspect ratio and relies on the default ``video`` output format.
    """

    aspect_ratio: VideoAspectRatio | None = None
    format: VideoFormat | None = None


class MusicOptions(_MediaOptions):
    """Options for ``MediaTool.MUSIC``.

    If omitted, the live frontend sends no option fields (the server chooses
    the defaults from the prompt; effectively custom duration/vocals/genre).
    """

    duration: MusicDuration | None = None
    vocals: MusicVocals | None = None
    genre: MusicGenre | None = None


def resolve_media_tool(
    tool: MediaTool | str | Sequence[MediaTool | str] | None,
) -> MediaTool | None:
    """Normalize a single-selected tool value, rejecting multiple choices."""
    if tool is None:
        return None
    if isinstance(tool, (str, MediaTool)):
        return MediaTool(tool)
    if isinstance(tool, Sequence):
        items = list(tool)
        if len(items) != 1:
            raise ValueError(
                f"Only one tool can be selected at a time, got {len(items)}: {items!r}"
            )
        return MediaTool(items[0])
    raise TypeError(f"Unsupported tool value: {tool!r}")
