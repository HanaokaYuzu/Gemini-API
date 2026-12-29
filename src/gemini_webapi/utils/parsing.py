import contextlib
import difflib
import re
import reprlib
from typing import Any

import msgspec

from gemini_webapi.constants import GENERATED_IMAGE_ID_RE

from .logger import logger

_XSSI_PREFIX = ")]}'"
_LENGTH_MARKER_PATTERN = re.compile(r"([0-9]+)\n")
# Avoid quadratic backtracking; matching semantics unchanged.
_FLICKER_ESC_RE = re.compile(r"(?<!\\)\\+[`*_~].*$")


def get_clean_text(s: str) -> str:
    """Clean Gemini text by removing trailing code block artifacts and temporary escapes of Markdown markers."""
    if not s:
        return ""

    s = s.removesuffix("\n```")

    first_backslash = s.find("\\")
    if first_backslash < 0:
        return s
    match = _FLICKER_ESC_RE.search(s, first_backslash)
    if match is None:
        return s
    return s[: match.start()] + s[match.end() :]


def get_delta_by_fp_len(new_raw: str, last_sent_clean: str, is_final: bool) -> tuple[str, str]:
    """Calculate text delta by aligning stable content and matching volatile symbols.
    Handles temporary flicker at ends and permanent escaping drift during code block transitions.
    Uses SequenceMatcher to robustly handle middle-string modifications.
    """
    new_c = new_raw if is_final else get_clean_text(new_raw)

    if new_c.startswith(last_sent_clean):
        return new_c.removeprefix(last_sent_clean), new_c

    # Find the matching suffix to handle differences gracefully
    search_len = min(3000, max(1000, len(last_sent_clean)))
    search_len = min(search_len, len(last_sent_clean), len(new_c))

    if search_len == 0:
        return new_c, new_c

    tail_last = last_sent_clean[-search_len:]
    tail_new = new_c[-search_len:]

    sm = difflib.SequenceMatcher(None, tail_last, tail_new)
    if blocks := [b for b in sm.get_matching_blocks() if b.size > 0]:
        last_match = blocks[-1]
        match_end = last_match.b + last_match.size
        return tail_new[match_end:], new_c

    # Fallback to full string if tail didn't match at all
    sm = difflib.SequenceMatcher(None, last_sent_clean, new_c)
    if blocks := [b for b in sm.get_matching_blocks() if b.size > 0]:
        last_match = blocks[-1]
        match_end = last_match.b + last_match.size
        return new_c[match_end:], new_c

    return new_c, new_c


def get_nested_value(
    data: Any, path: list[int | str], default: Any = None, verbose: bool = False
) -> Any:
    """Safely navigate through a nested structure (list or dict) using a sequence of keys/indices.

    Parameters
    ----------
    data: `Any`
        The nested structure to traverse.
    path: `list[int | str]`
        A list of indices or keys representing the path.
    default: `Any`
        Value to return if the path is invalid.
    verbose: `bool`
        If True, log debug information when the path cannot be fully traversed.

    """
    current = data

    for i, key in enumerate(path):
        match current, key:
            case list(), int() if -len(current) <= key < len(current):
                current = current[key]
            case dict(), str() if key in current:
                current = current[key]
            case _:
                if verbose:
                    logger.debug(
                        f"Safe navigation: path {path} ended at index {i} (key '{key}'), "
                        f"returning default. Context: {reprlib.repr(current)}"
                    )
                return default

    return current if current is not None else default


def get_sparse_bundle(container: Any) -> dict | None:
    """The dict of sparse entries a structured array carries in its final slot.

    Low-index entries occupy their positional index, while sparse high-index
    entries are collected into a dict keyed by their 1-based index. That dict
    is always the array's last element, so its index moves with the array's
    length - index 0 of a one-element block on a music turn, index 8 of a
    nine-element block on a finished research turn - and cannot be anchored to.
    """
    if isinstance(container, list) and container and isinstance(container[-1], dict):
        return container[-1]
    return None


def get_field(container: Any, index: int, default: Any = None) -> Any:
    """Read entry `index` from whichever structured representation carries it.

    Checks the positional slot first, then the sparse bundle described in
    :func:`get_sparse_bundle`. Only one of the two ever holds a given entry.
    """
    if not isinstance(container, list) or not container:
        return default

    value = container[index] if 0 <= index < len(container) else None
    # A dict in that slot is the sparse bundle itself, not the entry's value
    if value in (None, [], {}) or isinstance(value, dict):
        bundle = get_sparse_bundle(container)
        value = bundle.get(str(index + 1)) if bundle else None

    return default if value in (None, [], {}) else value


def get_rich_content_field(candidate_data: Any, index: int, default: Any = None) -> Any:
    """Read an entry from a candidate's rich-content block."""
    return get_field(get_nested_value(candidate_data, [12]), index, default)


def extract_generated_image_id(value: Any) -> str:
    """Extract a generated-image content id from its legacy list or live string form."""
    if isinstance(value, list):
        return extract_generated_image_id(value[0]) if value else ""
    if not isinstance(value, str):
        return ""
    if match := GENERATED_IMAGE_ID_RE.search(value):
        return match.group(0)
    stripped = value.strip().lstrip("<").rstrip(">").strip()
    return stripped if stripped.startswith(("http://", "https://")) else ""


class StreamingFrameParser:
    """Incrementally parse Google's length-prefixed streaming frames without
    rescanning unfinished frame payloads after every network chunk.

    The parser keeps the incomplete frame state internally. Complete frames are
    decoded and returned from :meth:`feed`, while partial frames remain buffered
    until enough text arrives. The length marker is interpreted as UTF-16 code
    units to match JavaScript string length semantics used by Google.
    """

    def __init__(self) -> None:
        """Initialize an empty streaming parser state."""
        self.buffer = ""
        self.expected_units: int | None = None
        self.payload_start = 0
        self.scanned_chars = 0
        self.scanned_units = 0
        self.prefix_checked = False

    def reset(self) -> None:
        """Clear buffered text and any in-progress frame state."""
        self.buffer = ""
        self._reset_frame_state()
        self.prefix_checked = False

    def feed(self, content: str) -> list[Any]:
        """Add decoded stream text and return all complete JSON frames.

        Parameters
        ----------
        content: `str`
            Newly decoded stream text from the HTTP response.

        Returns
        -------
        `list[Any]`
            Parsed JSON envelopes completed by this feed call.

        """
        if not isinstance(content, str):
            raise TypeError(
                f"Input content is expected to be a string, got {type(content).__name__} instead."
            )

        if content:
            self.buffer += content

        self._strip_prefix_once()

        parsed_frames = []
        while (
            self.expected_units is not None or self._read_length_marker()
        ) and self.expected_units is not None:
            self._scan_available_payload()
            if self.scanned_units < self.expected_units:
                break

            end_pos = self.payload_start + self.scanned_chars
            chunk = self.buffer[self.payload_start : end_pos]
            self.buffer = self.buffer[end_pos:]
            self._reset_frame_state()

            if not chunk.strip():
                continue

            try:
                parsed = msgspec.json.decode(chunk)
            except msgspec.DecodeError:
                logger.debug(
                    f"Failed to parse streaming frame with length {len(chunk)}. "
                    f"Frame content: {reprlib.repr(chunk)}"
                )
                continue

            if isinstance(parsed, list):
                parsed_frames.extend(parsed)
            else:
                parsed_frames.append(parsed)

        return parsed_frames

    def flush(self) -> list[Any]:
        """Parse any complete frame left after the decoder has emitted final text."""
        return self.feed("")

    def _reset_frame_state(self) -> None:
        """Clear only the currently tracked frame metadata."""
        self.expected_units = None
        self.payload_start = 0
        self.scanned_chars = 0
        self.scanned_units = 0

    def _strip_prefix_once(self) -> None:
        """Remove Google's anti-XSSI prefix once enough leading text is available."""
        if self.prefix_checked:
            return

        if len(self.buffer) < len(_XSSI_PREFIX) and _XSSI_PREFIX.startswith(self.buffer):
            return

        if self.buffer.startswith(_XSSI_PREFIX):
            self.buffer = self.buffer.removeprefix(_XSSI_PREFIX).lstrip()

        self.prefix_checked = True

    def _read_length_marker(self) -> bool:
        """Read the next frame length marker when the marker is fully buffered."""
        consumed_pos = 0
        total_len = len(self.buffer)
        while consumed_pos < total_len and self.buffer[consumed_pos].isspace():
            consumed_pos += 1

        if consumed_pos:
            self.buffer = self.buffer[consumed_pos:]
            total_len = len(self.buffer)

        if total_len == 0:
            return False

        match = _LENGTH_MARKER_PATTERN.match(self.buffer)
        if not match:
            return False
        length_val = match.group(1)
        self.expected_units = int(length_val)
        # Google's length counts the newline after the marker as well as the
        # trailing newline after the JSON payload, so the frame content starts
        # at len(length_val), not after the matched newline.
        self.payload_start = len(length_val)
        self.scanned_chars = 0
        self.scanned_units = 0
        return True

    def _scan_available_payload(self) -> None:
        """Advance UTF-16 unit accounting over only the newly buffered payload text."""
        if self.expected_units is None:
            return

        idx = self.payload_start + self.scanned_chars
        limit = len(self.buffer)
        if idx >= limit or self.scanned_units >= self.expected_units:
            return

        remaining_units = self.expected_units - self.scanned_units
        # First frame consumes at most remaining_units chars.
        segment = self.buffer[idx : min(limit, idx + remaining_units)]
        if segment.isascii():
            units = len(segment)
        else:
            # UTF-16 units: BMP=1, non-BMP=2 (JS string length).
            units = len(segment.encode("utf-16-le", "surrogatepass")) // 2
        if units <= remaining_units:
            self.scanned_chars += len(segment)
            self.scanned_units += units
            return

        # Fallback for surrogate-pair boundaries.
        while self.scanned_units < self.expected_units and idx < limit:
            unit_count = 2 if ord(self.buffer[idx]) > 0xFFFF else 1
            if self.scanned_units + unit_count > self.expected_units:
                break
            self.scanned_units += unit_count
            self.scanned_chars += 1
            idx += 1


def extract_json_payload_from_response(text: str) -> Any:
    """Extract JSON content from a Google API response preserving its shape.

    Handles anti-XSSI prefixes, length-prefixed frames, raw JSON, and NDJSON.
    """
    if not isinstance(text, str):
        raise TypeError(
            f"Input text is expected to be a string, got {type(text).__name__} instead."
        )

    content = text.removeprefix(_XSSI_PREFIX)
    content = content.lstrip()

    if content and (content[0].isdigit() or content.startswith(_XSSI_PREFIX)):
        frame_parser = StreamingFrameParser()
        result = frame_parser.feed(content)
        result.extend(frame_parser.flush())
        if result:
            return result

    # Extract the entire content if parsing by frames failed
    content_stripped = content.strip()
    with contextlib.suppress(msgspec.DecodeError):
        return msgspec.json.decode(content_stripped)

    # Extract with NDJSON
    collected_lines = []
    for line in content_stripped.splitlines():
        line = line.strip()
        if not line:
            continue

        try:
            parsed = msgspec.json.decode(line)
        except msgspec.DecodeError:
            continue

        if isinstance(parsed, list):
            collected_lines.extend(parsed)
        elif isinstance(parsed, dict):
            collected_lines.append(parsed)

    if collected_lines:
        return collected_lines

    raise ValueError("Could not find a valid JSON object or array in the response.")


def extract_json_from_response(text: str) -> list:
    """Extract and normalize JSON content from a Google API response.

    Length-prefixed responses are parsed through the same incremental frame
    parser used by streaming code so frame parsing behavior stays centralized.
    """
    parsed = extract_json_payload_from_response(text)
    return parsed if isinstance(parsed, list) else [parsed]


def iter_nested(data: Any):
    """Yield a value and every nested list value or dict value."""
    yield data
    if isinstance(data, list):
        for item in data:
            yield from iter_nested(item)
    elif isinstance(data, dict):
        for item in data.values():
            yield from iter_nested(item)
