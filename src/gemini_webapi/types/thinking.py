"""Thinking levels exposed by the Gemini web frontend.

The web UI offers a three-level control. The values below map to the internal
request values sent for each level:

* ``low``    -> ``THINKING_LEVEL_STANDARD``
* ``medium`` -> ``THINKING_LEVEL_MEDIUM``
* ``high``   -> ``THINKING_LEVEL_EXTENDED``
"""

from enum import StrEnum


class ThinkingLevel(StrEnum):
    """User-selectable reasoning depth."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# Internal request values for each thinking level.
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
    """Return the internal request value for a thinking level.

    ``None`` maps to ``low``, the web UI's default selection.
    """
    level = resolve_thinking_level(value) or ThinkingLevel.LOW
    return _THINKING_LEVEL_FIELDS[level]
