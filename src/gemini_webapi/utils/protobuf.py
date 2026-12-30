"""Minimal protobuf wire-format helpers used by the WebChannel transport.

Only the wire types Gemini's ``processSession`` payloads use are handled: varints,
length-delimited fields, and fixed-width numbers. The helpers intentionally avoid a
generated schema so protocol changes can be patched in one place.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

WIRE_VARINT = 0
WIRE_FIXED64 = 1
WIRE_LENGTH = 2
WIRE_FIXED32 = 5

# Fields are stored as ``{field_number: value}``; repeated fields are naturally
# represented by a list. ``None`` is skipped by the encoder.
Message = dict[int, Any]


def read_varint(buf: bytes, pos: int = 0) -> tuple[int, int]:
    """Read a base-128 varint and return ``(value, next_position)``."""
    value = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
        if shift > 63:
            break
    raise ValueError("Truncated varint")


def encode_varint(value: int) -> bytes:
    """Encode an unsigned integer as a base-128 varint."""
    if value < 0:
        raise ValueError("Varints must be unsigned")
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _encode_field(number: int, value: Any) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bool):
        value = int(value)

    if isinstance(value, int):
        return encode_varint(number << 3 | WIRE_VARINT) + encode_varint(value)

    if isinstance(value, str):
        value = value.encode("utf-8")

    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        return encode_varint(number << 3 | WIRE_LENGTH) + encode_varint(len(data)) + data

    if isinstance(value, dict):
        data = encode_message(value)
        return encode_varint(number << 3 | WIRE_LENGTH) + encode_varint(len(data)) + data

    raise TypeError(f"Unsupported protobuf value for field {number}: {type(value).__name__}")


def encode_message(message: Message) -> bytes:
    """Encode a mapping of field number to value(s)."""
    out = bytearray()
    for number in sorted(message):
        value = message[number]
        if isinstance(value, list):
            for item in value:
                out.extend(_encode_field(number, item))
        else:
            out.extend(_encode_field(number, value))
    return bytes(out)


def parse_message(buf: bytes) -> Message:
    """Parse a protobuf message into ``{field_number: value}``.

    Length-delimited values are returned as ``bytes``. Callers can inspect them
    with :func:`get_path` or decode them as nested messages when needed.
    """
    fields: Message = {}
    pos = 0
    while pos < len(buf):
        key, pos = read_varint(buf, pos)
        number = key >> 3
        wire = key & 0x07

        if wire == WIRE_VARINT:
            value, pos = read_varint(buf, pos)
        elif wire == WIRE_LENGTH:
            length, pos = read_varint(buf, pos)
            if pos + length > len(buf):
                raise ValueError("Truncated length-delimited field")
            value = buf[pos : pos + length]
            pos += length
        elif wire == WIRE_FIXED64:
            if pos + 8 > len(buf):
                raise ValueError("Truncated fixed64 field")
            value = int.from_bytes(buf[pos : pos + 8], "little")
            pos += 8
        elif wire == WIRE_FIXED32:
            if pos + 4 > len(buf):
                raise ValueError("Truncated fixed32 field")
            value = int.from_bytes(buf[pos : pos + 4], "little")
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type: {wire}")

        if number in fields:
            existing = fields[number]
            if isinstance(existing, list):
                existing.append(value)
            else:
                fields[number] = [existing, value]
        else:
            fields[number] = value

    return fields


def _first(value: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else None
    return value


def get_field(message: Any, number: int, default: Any = None) -> Any:
    """Return a top-level field, unwrapping a single value from repeated fields."""
    if not isinstance(message, dict):
        return default
    value = message.get(number)
    if value is None:
        return default
    if isinstance(value, list):
        return value[0] if value else default
    return value


def get_path(message: Any, path: Iterable[int], default: Any = None) -> Any:
    """Resolve a nested field path, decoding length-delimited messages on demand."""
    current = message
    for number in path:
        value = get_field(current, number)
        if value is None:
            return default
        if isinstance(value, (bytes, bytearray, memoryview)):
            try:
                value = parse_message(bytes(value))
            except ValueError:
                return default
        current = value
    return current


def get_string(message: Any, path: Iterable[int], default: str = "") -> str:
    """Resolve a field and decode it as UTF-8 text.

    The final field is decoded directly: parsing it as a nested message would
    corrupt ordinary string values.
    """
    parts = list(path)
    if not parts:
        return default
    parent = get_path(message, parts[:-1]) if len(parts) > 1 else message
    value = get_field(parent, parts[-1])
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return default
    return value if isinstance(value, str) else default
