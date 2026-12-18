"""Build the model-selection headers used by Gemini's web frontend.

The web app sends two representations of the same selector:

* ``x-goog-ext-525001261-jspb`` - a sparse JSON/JSPB array for ``batchexecute``.
* ``x-goog-ext-525001261-bin`` - the protobuf equivalent used by the
  ``processSession`` WebChannel.

Keep the two builders together so a protocol change is applied once.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field

import msgspec

from .protobuf import encode_message, encode_varint

MODEL_HEADER_KEY = "x-goog-ext-525001261-jspb"
MODEL_HEADER_BIN_KEY = "x-goog-ext-525001261-bin"
MODEL_HEADER_73010989_KEY = "x-goog-ext-73010989-jspb"
MODEL_HEADER_73010989_BIN_KEY = "x-goog-ext-73010989-bin"
MODEL_HEADER_73010990_BIN_KEY = "x-goog-ext-73010990-bin"
MODEL_HEADER_525005358_KEY = "x-goog-ext-525005358-jspb"
MODEL_HEADER_525005358_BIN_KEY = "x-goog-ext-525005358-bin"

# Capability ids advertised by the web client. This is deliberately separate
# from account capability flags: it describes what the client supports, not
# what the account may use.
CLIENT_CAPABILITIES = [4, 33, 22, 5, 6, 8, 16, 19, 20, 38, 41, 43, 52]

# Default model-slug index in the JSON header; configurable because it has
# moved before.
DEFAULT_SLUG_INDEX = 24
DEFAULT_TRAILING_FLAGS = [1, None, None, None, 1]
DEFAULT_MODEL_NUMBER = 6

# The model header carries a running active-time snapshot in field 20.1 and
# resets it after every build. A headless client has no page visibility/input
# tracker, so approximate active duration with monotonic time between builds.
_last_time_usage_snapshot = time.monotonic()


def _duration_message(milliseconds: float) -> dict[int, int]:
    """Encode a protobuf ``Duration`` message (field 20.1) from milliseconds."""
    seconds = int(milliseconds // 1000)
    nanos = int((milliseconds - seconds * 1000) * 1_000_000)
    return {1: seconds, 2: nanos}


def _timestamp_message(epoch_ms: int) -> dict[int, int]:
    """Encode a protobuf ``Timestamp`` message from ``Date.now()``-style ms."""
    seconds = epoch_ms // 1000
    nanos = (epoch_ms % 1000) * 1_000_000
    return {1: seconds, 2: nanos}


def _time_usage_duration_ms() -> float:
    global _last_time_usage_snapshot
    now = time.monotonic()
    elapsed_ms = max(0.0, (now - _last_time_usage_snapshot) * 1000)
    _last_time_usage_snapshot = now
    return elapsed_ms


@dataclass(slots=True)
class ModelHeaderContext:
    """Everything needed to describe a model to the web frontend."""

    model_id: str = ""
    model_number: int = DEFAULT_MODEL_NUMBER
    capacity: int = 1
    capacity_field: int = 12
    thinking: bool = False
    thinking_level: int = 1
    temporary: bool = False
    language: str = "en"
    build_label: str | None = None
    session_uuid: str = ""
    request_uuid: str = ""
    timezone: str = "UTC"
    capability_ids: list[int] = field(default_factory=lambda: list(CLIENT_CAPABILITIES))
    slug: str | None = None
    slug_index: int = DEFAULT_SLUG_INDEX


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def build_model_header_json(ctx: ModelHeaderContext, *, include_model: bool = True) -> str:
    """Return the sparse JSON array used by ``x-goog-ext-525001261-jspb``."""
    # 29 slots cover header index 28, the highest index used.
    header: list[object] = [None] * 29
    header[0] = 1
    header[6] = ctx.language
    if ctx.temporary:
        header[7] = 1
    header[8] = list(ctx.capability_ids)
    if include_model:
        header[14] = ctx.model_number
        if ctx.thinking or ctx.thinking_level != 1:
            header[15] = ctx.thinking_level
    if ctx.session_uuid:
        header[16] = ctx.session_uuid
    if ctx.build_label:
        header[17] = [ctx.build_label]
    if include_model and ctx.slug and 0 <= ctx.slug_index < len(header):
        header[ctx.slug_index] = ctx.slug
    header[27] = ctx.timezone
    header[28] = DEFAULT_TRAILING_FLAGS if include_model else [1]
    return msgspec.json.encode(header).decode("utf-8")


def _capability_bytes(capability_ids: list[int]) -> bytes:
    return b"".join(encode_varint(value) for value in capability_ids)


def build_model_header_bin(ctx: ModelHeaderContext) -> str:
    """Return the base64 protobuf used by ``x-goog-ext-525001261-bin``."""
    now_ms = time.time_ns() // 1_000_000
    message: dict[int, object] = {
        1: 1,
        5: ctx.model_id,
        7: ctx.language,
        8: 1 if ctx.temporary else 0,
        9: _capability_bytes(ctx.capability_ids),
        15: ctx.model_number,
        17: ctx.session_uuid,
        18: {
            1: ctx.build_label or "",
            5: {1: 3},
        },
        20: {
            # Active-time snapshot: 1 = duration since the previous header,
            # 2 = current timestamp (millisecond precision), 3 = IANA timezone.
            1: _duration_message(_time_usage_duration_ms()),
            2: _timestamp_message(now_ms),
            3: ctx.timezone,
        },
        28: ctx.timezone,
        29: {1: 1, 5: 1},
    }
    # Capacity is a oneof between proto fields 12 (tier) and 13 (promo).
    message[13 if ctx.capacity_field == 13 else 12] = ctx.capacity
    if ctx.thinking or ctx.thinking_level != 1:
        message[16] = ctx.thinking_level
    return _b64(encode_message(message))


def build_client_context_bin(ctx: ModelHeaderContext, *, session_uuid: str | None = None) -> str:
    """Return the lighter client header used by the usage GraphQL request."""
    message = {
        1: 1,
        7: ctx.language,
        9: _capability_bytes(ctx.capability_ids),
        17: session_uuid or ctx.session_uuid,
        18: {1: ctx.build_label or ""},
        28: ctx.timezone,
        29: {1: 1, 5: 1},
    }
    return _b64(encode_message(message))


def build_session_header_bin(session_uuid: str) -> str:
    """Return ``x-goog-ext-525005358-bin`` for one request."""
    return _b64(encode_message({1: session_uuid, 2: 1}))


def build_model_headers(
    ctx: ModelHeaderContext,
    *,
    session_uuid: str | None = None,
    include_model: bool = True,
) -> dict[str, str]:
    """Build every model-selection header for one request.

    ``session_uuid`` overrides ``ctx.session_uuid`` for callers that generate a
    fresh id per request. ``include_model`` omits model-specific fields for
    requests sent before the model list is initialized. The returned dictionary
    is safe to merge into a ``curl_cffi`` header mapping.
    """
    if session_uuid:
        ctx = ModelHeaderContext(
            model_id=ctx.model_id,
            model_number=ctx.model_number,
            capacity=ctx.capacity,
            capacity_field=ctx.capacity_field,
            thinking=ctx.thinking,
            thinking_level=ctx.thinking_level,
            temporary=ctx.temporary,
            language=ctx.language,
            build_label=ctx.build_label,
            session_uuid=session_uuid,
            request_uuid=ctx.request_uuid,
            timezone=ctx.timezone,
            capability_ids=ctx.capability_ids,
            slug=ctx.slug,
            slug_index=ctx.slug_index,
        )

    request_uuid = ctx.request_uuid or ctx.session_uuid

    return {
        MODEL_HEADER_KEY: build_model_header_json(ctx, include_model=include_model),
        MODEL_HEADER_BIN_KEY: build_model_header_bin(ctx),
        MODEL_HEADER_73010989_KEY: "[0]" if include_model else "[]",
        MODEL_HEADER_73010989_BIN_KEY: _b64(encode_message({1: 0})),
        MODEL_HEADER_73010990_BIN_KEY: _b64(encode_message({1: 0, 2: 0, 3: 0})),
        MODEL_HEADER_525005358_KEY: msgspec.json.encode([request_uuid, 1]).decode("utf-8"),
        MODEL_HEADER_525005358_BIN_KEY: build_session_header_bin(request_uuid),
    }
