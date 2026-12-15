"""Thinking levels exposed by the current Gemini web frontend.

The web UI replaced the old binary "extended thinking" switch with a
three-level control. The values below are the protobuf enum values the live
web client sends in request field 81:

* ``low``    -> ``THINKING_LEVEL_STANDARD`` (1)
* ``medium`` -> ``THINKING_LEVEL_MEDIUM`` (4)
* ``high``   -> ``THINKING_LEVEL_EXTENDED`` (2)

Captured from ``boq_gemini-web-uiserver_20261214.00_p0`` by selecting each
level in the model picker and inspecting the ``processSession`` context frame.
"""

from enum import StrEnum


class ThinkingLevel(StrEnum):
    """User-selectable reasoning depth."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# Request field 81 values, mapped from the labels the UI shows ("Thấp",
# "Trung bình", "Cao" in the vi-VN UI used for the capture).
_THINKING_LEVEL_FIELDS = {
    ThinkingLevel.LOW: 1,
    ThinkingLevel.MEDIUM: 4,
    ThinkingLevel.HIGH: 2,
}


def resolve_thinking_level(value: "ThinkingLevel | str | None") -> ThinkingLevel | None:
    """Normalize a user-supplied thinking level, or return ``None``.

    Raises ``ValueError`` for anything other than ``low``, ``medium`` or
    ``high`` so typos never silently downgrade a request.
    """
    if value is None or value == "":
        return None
    try:
        return ThinkingLevel(str(value).strip().lower())
    except ValueError:
        choices = ", ".join(level.value for level in ThinkingLevel)
        raise ValueError(f"thinking_level must be one of: {choices}") from None


def thinking_level_field(value: "ThinkingLevel | str | None") -> int:
    """Return the request field 81 value for a thinking level.

    ``None`` maps to ``low``, the web UI's default selection.
    """
    level = resolve_thinking_level(value) or ThinkingLevel.LOW
    return _THINKING_LEVEL_FIELDS[level]
