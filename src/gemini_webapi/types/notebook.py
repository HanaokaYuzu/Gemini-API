from __future__ import annotations

import re
from enum import IntEnum
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from gemini_webapi.constants import NOTEBOOK_URL_PREFIX

_NOTEBOOK_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


class NotebookType(IntEnum):
    """Notebook mode exposed by the Gemini web create screen."""

    ORGANIZE = 1
    STUDY = 3


class Notebook(BaseModel):
    """A Gemini Notebook (project space synced with NotebookLM).

    Parameters
    ----------
    id: `str`
        Notebook UUID.
    title: `str`
        Display title.
    instructions: `str`, optional
        Custom notebook-level instructions, applied automatically to chats.
    memory_enabled: `bool`, optional
        Whether Gemini considers all conversations in this notebook when answering.
    type: `NotebookType | int`, optional
        Notebook mode (`ORGANIZE` = 1, `STUDY` = 3).
    emoji: `str`, optional
        Notebook icon emoji.
    created_at: `float | None`, optional
        Creation timestamp in epoch seconds.
    updated_at: `float | None`, optional
        Last update timestamp in epoch seconds.
    colors: `list[list[str]] | None`, optional
        Theme color triplets returned by the live web app.
    """

    id: str
    title: str
    description: str = ""
    instructions: str = ""
    memory_enabled: bool = True
    type: NotebookType | int = NotebookType.ORGANIZE
    emoji: str = "📖"
    created_at: float | None = None
    updated_at: float | None = None
    colors: list[list[str]] = Field(default_factory=list)

    @property
    def resource_name(self) -> str:
        """Internal Notebook resource name."""

        return f"notebooks/{self.id}"

    @property
    def url(self) -> str:
        """Notebook web URL."""

        return f"{NOTEBOOK_URL_PREFIX}/{self.id}"

    def __str__(self) -> str:
        return f"{self.title} ({self.id})"

    def __repr__(self) -> str:
        return (
            f"Notebook(id={self.id!r}, title={self.title!r}, "
            f"type={self.type!r}, memory_enabled={self.memory_enabled!r})"
        )


def normalize_notebook_id(value: Notebook | str | None) -> str | None:
    """Return the Notebook UUID for an object, id, resource name, or URL."""

    if value is None:
        return None
    if isinstance(value, Notebook):
        candidate = value.id.strip()
        return candidate if _NOTEBOOK_ID_RE.fullmatch(candidate) else None
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    if not text:
        return None

    candidate = text
    if text.startswith("notebooks/"):
        candidate = text.removeprefix("notebooks/")
        if "/" in candidate or "?" in candidate or "#" in candidate:
            return None
    elif "://" in text:
        parsed = urlsplit(text)
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) != 2 or parts[0] != "notebook":
            return None
        candidate = parts[1]
    elif "/" in text:
        parts = [part for part in text.split("/") if part]
        if len(parts) != 2 or parts[0] != "notebook":
            return None
        candidate = parts[1]

    candidate = candidate.strip().strip("/")
    return candidate if _NOTEBOOK_ID_RE.fullmatch(candidate) else None


def notebook_resource(value: Notebook | str | None) -> str | None:
    """Return the Notebook resource name for a reference."""

    notebook_id = normalize_notebook_id(value)
    return f"notebooks/{notebook_id}" if notebook_id else None


def parse_notebook_entry(entry: Any) -> Notebook | None:
    """Parse a Notebook entry from an API response."""

    if not isinstance(entry, list) or len(entry) < 2:
        return None
    notebook_id = normalize_notebook_id(entry[0])
    info = entry[1]
    if not notebook_id or not isinstance(info, list) or not info:
        return None

    title = info[0] if isinstance(info[0], str) else ""
    description = info[1] if len(info) > 1 and isinstance(info[1], str) else ""

    instructions = ""
    if len(entry) > 2 and isinstance(entry[2], list):
        instruction_parts = [part for part in entry[2] if isinstance(part, str) and part]
        instructions = "\n".join(instruction_parts)

    colors: list[list[str]] = []
    if len(info) > 6 and isinstance(info[6], list):
        for index in (3, 4):
            color_set = info[6][index] if len(info[6]) > index else None
            if isinstance(color_set, list) and all(isinstance(c, str) for c in color_set):
                colors.append(list(color_set))

    notebook_type: int = int(NotebookType.ORGANIZE)
    if len(info) > 12 and isinstance(info[12], list) and len(info[12]) > 4:
        raw_type = info[12][4]
        if isinstance(raw_type, int) and not isinstance(raw_type, bool):
            notebook_type = raw_type

    emoji = "📖"
    memory_enabled = True
    created_at: float | None = None
    updated_at: float | None = None
    if len(info) > 14 and isinstance(info[14], list):
        meta = info[14]
        if meta and isinstance(meta[0], str) and meta[0]:
            emoji = meta[0]
        if len(meta) > 1 and isinstance(meta[1], list) and len(meta[1]) >= 2:
            created_at = _parse_timestamp(meta[1])
        if len(meta) > 4 and isinstance(meta[4], list) and len(meta[4]) >= 2:
            updated_at = _parse_timestamp(meta[4])
        if len(meta) > 6 and meta[6] is not None:
            memory_enabled = bool(meta[6])

    return Notebook(
        id=notebook_id,
        title=title,
        description=description,
        instructions=instructions,
        memory_enabled=memory_enabled,
        type=notebook_type,
        emoji=emoji,
        created_at=created_at,
        updated_at=updated_at,
        colors=colors,
    )


def _parse_timestamp(value: list[Any]) -> float | None:
    try:
        seconds = float(value[0])
        nanos = float(value[1]) if len(value) > 1 and value[1] is not None else 0.0
    except (TypeError, ValueError):
        return None
    return seconds + nanos / 1e9
