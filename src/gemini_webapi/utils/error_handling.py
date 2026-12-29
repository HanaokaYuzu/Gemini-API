"""Shared Gemini server-error decoding and classification.

The live web frontend classifies errors by structured numeric codes from
``google.rpc.Status`` / ``BardErrorInfo`` payloads and gRPC status codes, never
by localized display messages. These helpers centralize that mapping for both
WebChannel/processSession and batchexecute responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from gemini_webapi.constants import QUOTA_ERROR_CODES, ErrorCode
from gemini_webapi.exceptions import (
    APIError,
    AuthError,
    ModelInvalidError,
    TemporarilyBlockedError,
    UsageLimitExceededError,
    format_recovery_time,
)
from gemini_webapi.utils.logger import logger
from gemini_webapi.utils.parsing import extract_json_from_response, iter_nested

_ERROR_CODE_BY_NAME = {
    name: int(code)
    for name, code in ErrorCode.__members__.items()
    if name != "MODEL_HEADER_INVALID"
}
_ERROR_CODE_VALUES = frozenset(int(code) for code in ErrorCode)
_DOMAIN_ERROR_CODES = _ERROR_CODE_VALUES | {8, 16, 401, 429}
_QUOTA_ERROR_CODE_VALUES = frozenset(int(c) for c in QUOTA_ERROR_CODES)
_RESET_TIME_KEYS = (
    "nextResetTime",
    "next_reset_time",
    "nextResetTimestamp",
    "resetTime",
    "reset_time",
    "quotaResetTime",
)


def parse_reset_time(value: Any) -> Any:
    """Parse a server next-reset timestamp into an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
        if seconds > 1e12:  # milliseconds
            seconds /= 1000.0
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        iso = text
        if iso.endswith("Z"):
            iso = f"{iso.removesuffix('Z')}+00:00"
        try:
            parsed = datetime.fromisoformat(iso)
            return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            try:
                return parse_reset_time(float(text))
            except ValueError:
                return text
    if isinstance(value, dict):
        if "seconds" in value:
            try:
                seconds = float(value.get("seconds") or 0)
                nanos = float(value.get("nanos") or 0)
                return datetime.fromtimestamp(seconds + nanos / 1e9, tz=UTC)
            except (TypeError, ValueError, OverflowError, OSError):
                return None
        for key in _RESET_TIME_KEYS:
            if key in value:
                parsed = parse_reset_time(value[key])
                if parsed is not None:
                    return parsed
    return None


def _parse_jspb_timestamp(value: Any) -> Any:
    if isinstance(value, dict):
        if "seconds" in value or any(key in value for key in _RESET_TIME_KEYS):
            return parse_reset_time(value)
        return None
    if isinstance(value, list) and value:
        if isinstance(value[0], list):
            return _parse_jspb_timestamp(value[0])
        if isinstance(value[0], (int, float, str)) and not isinstance(value[0], bool):
            nanos = value[1] if len(value) > 1 else 0
            try:
                seconds = float(value[0])
                nanos_float = float(nanos or 0)
                if seconds > 1e12:
                    seconds /= 1000.0
                return datetime.fromtimestamp(seconds + nanos_float / 1e9, tz=UTC)
            except (TypeError, ValueError, OverflowError, OSError):
                return None
    return None


def _find_reset_time(node: Any) -> Any:
    """Find a next-reset timestamp anywhere in an error detail payload."""
    if isinstance(node, dict):
        if "1002" in node:
            parsed = _parse_jspb_timestamp(node["1002"])
            if parsed is not None:
                return parsed
        if "seconds" in node and isinstance(node.get("seconds"), (int, float, str)):
            parsed = parse_reset_time(node)
            if parsed is not None and not isinstance(parsed, dict):
                return parsed
        for key in _RESET_TIME_KEYS:
            if key in node:
                parsed = parse_reset_time(node[key])
                if parsed is not None:
                    return parsed
        for key, value in node.items():
            if isinstance(value, (dict, list)) or (
                isinstance(value, str)
                and ("extension" in key.lower() or "DailyLimitReached" in key)
            ):
                parsed = _find_reset_time(value)
                if parsed is not None:
                    return parsed
    elif isinstance(node, list):
        for item in node:
            parsed = _find_reset_time(item)
            if parsed is not None:
                return parsed
    return None


def _normalize_error_code(code: Any) -> int | str | None:
    if isinstance(code, bool):
        return None
    if isinstance(code, int):
        return code
    if isinstance(code, str):
        text = code.strip()
        if not text:
            return None
        if text in _ERROR_CODE_BY_NAME:
            return _ERROR_CODE_BY_NAME[text]
        return int(text) if text.isdigit() else text
    return None


def _is_quota_error(code: Any) -> bool:
    return isinstance(code, int) and code in _QUOTA_ERROR_CODE_VALUES


def _raise_generation_error(
    code: Any, message: str, *, reset_time: Any = None, code_name: str = ""
) -> None:
    """Map known generation error codes to typed exceptions."""
    normalized_code = _normalize_error_code(code)
    if _is_quota_error(normalized_code):
        recovery = format_recovery_time(reset_time)
        code_label = code_name or (
            ErrorCode(normalized_code).name
            if isinstance(normalized_code, int) and normalized_code in ErrorCode._value2member_map_
            else str(normalized_code)
        )
        logger.error(
            f"Usage limit exceeded ({code_label}): {message}"
            + (f" | Recovery time: {recovery}" if recovery else " | Recovery time: unknown")
        )
        raise UsageLimitExceededError(message, code=normalized_code, reset_time=reset_time)
    if isinstance(normalized_code, int) and normalized_code in (
        ErrorCode.MISMATCHED_BARD_MODE,
        ErrorCode.MODEL_HEADER_INVALID,
    ):
        raise ModelInvalidError(message)


def _handle_frame_error(error: dict[str, Any]) -> None:
    code = error.get("code")
    if code is None:
        code = error.get("status")
    message = str(error.get("message") or "")
    details = error.get("details")
    if not isinstance(details, list):
        details = error.get("errorDetails")
    reason = ""
    code_name = ""
    detail_message = ""
    reset_time = _find_reset_time(error)
    if isinstance(details, list):
        for detail in details:
            if isinstance(detail, dict):
                reason = reason or str(detail.get("reason") or "")
                if detail.get("code") is not None:
                    code = detail.get("code")
                code_name = str(detail.get("code") or code_name or "")
                visible = detail.get("userVisibleErrorMessage") or detail.get("message")
                if isinstance(visible, str) and visible.strip():
                    detail_message = visible.strip()
                parsed_reset = _find_reset_time(detail)
                if parsed_reset is not None:
                    reset_time = parsed_reset
            elif isinstance(detail, list):
                # JSON error detail shape used by batchexecute:
                # ["type.googleapis.com/...BardErrorInfo", [code, null, msg]]
                for nested in detail:
                    if isinstance(nested, list) and nested:
                        if isinstance(nested[0], (int, str)):
                            code = nested[0]
                            code_name = str(nested[0])
                        if len(nested) > 2 and isinstance(nested[2], str):
                            detail_message = nested[2]
                parsed_reset = _find_reset_time(detail)
                if parsed_reset is not None:
                    reset_time = parsed_reset
            elif isinstance(detail, str):
                reason = reason or detail
    for key in ("userVisibleErrorMessage", "message"):
        value = error.get(key)
        if isinstance(value, str) and value.strip() and not detail_message:
            detail_message = value.strip()
    text = detail_message or message or reason or "processSession request failed"
    normalized_code = _normalize_error_code(code)
    if normalized_code in (16, 401, int(ErrorCode.UNAUTHENTICATED)):
        raise AuthError(f"processSession authentication failed: {text}")
    if normalized_code in (8, 429, int(ErrorCode.RESOURCE_EXHAUSTED)):
        raise TemporarilyBlockedError(f"processSession rate-limited: {text}")
    _raise_generation_error(code, text, reset_time=reset_time, code_name=code_name)
    raise APIError(f"processSession failed ({code}): {text}")


def _raise_if_error_node(node: Any) -> None:
    if isinstance(node, dict):
        error = node.get("error")
        if isinstance(error, dict):
            _handle_frame_error(error)
        for value in node.values():
            _raise_if_error_node(value)
    elif isinstance(node, list):
        for item in node:
            _raise_if_error_node(item)


def raise_if_error(frame: Any) -> None:
    """Raise a typed error when a frame carries a WebChannel status error."""
    _raise_if_error_node(frame)


def _error_dict_has_domain_code(error: dict[str, Any]) -> bool:
    candidates = [error.get("code"), error.get("status")]
    details = error.get("details")
    if not isinstance(details, list):
        details = error.get("errorDetails")
    if isinstance(details, list):
        for detail in details:
            if isinstance(detail, dict):
                candidates.append(detail.get("code"))
            elif isinstance(detail, list):
                for nested in detail:
                    if isinstance(nested, list) and nested:
                        candidates.append(nested[0])
    return any(
        isinstance(normalized := _normalize_error_code(candidate), int)
        and normalized in _DOMAIN_ERROR_CODES
        for candidate in candidates
    )


def _error_payload_has_domain_code(node: Any) -> bool:
    return any(
        isinstance(item, dict)
        and isinstance(item.get("error"), dict)
        and _error_dict_has_domain_code(item["error"])
        for item in iter_nested(node)
    )


def raise_response_body_error(response: Any) -> None:
    try:
        text = getattr(response, "text", None)
    except Exception:
        return
    if not isinstance(text, str) or not text.strip():
        return
    try:
        frames = extract_json_from_response(text)
    except Exception:
        return
    if _error_payload_has_domain_code(frames):
        raise_if_error(frames)


@dataclass(slots=True)
class RpcErrorInfo:
    """Decoded live batchexecute ``google.rpc.Status`` / ``BardErrorInfo`` error."""

    rpcid: str = ""
    grpc_code: int = 0
    status_message: str = ""
    bard_code: int | None = None
    user_visible_message: str = ""
    reset_time: Any = None
    details: list[Any] = field(default_factory=list)

    @property
    def is_unauthenticated(self) -> bool:
        return self.grpc_code == 16 or self.bard_code == int(ErrorCode.UNAUTHENTICATED)

    @property
    def is_not_found(self) -> bool:
        return self.grpc_code == 5 or self.bard_code == int(ErrorCode.NOT_FOUND)

    @property
    def code(self) -> int | None:
        if self.bard_code not in (None, 0):
            return self.bard_code
        return self.grpc_code or None

    @property
    def message(self) -> str:
        return self.user_visible_message or self.status_message or "Unknown RPC error"


def parse_batchexecute_error(part: Any) -> RpcErrorInfo | None:
    """Parse the status from a live ``wrb.fr`` batchexecute part, if present."""
    if not isinstance(part, list) or len(part) <= 5 or part[0] != "wrb.fr":
        return None
    status = part[5]
    if not isinstance(status, list) or not status:
        return None
    rpcid = part[1] if isinstance(part[1], str) else ""
    grpc_code = status[0] if isinstance(status[0], int) and not isinstance(status[0], bool) else 0
    status_message = status[1].strip() if len(status) > 1 and isinstance(status[1], str) else ""
    details = status[2] if len(status) > 2 and isinstance(status[2], list) else []
    bard_code: int | None = None
    user_visible_message = ""
    for detail in details:
        if not isinstance(detail, list) or len(detail) < 2:
            continue
        type_url, value = detail[0], detail[1]
        if not isinstance(type_url, str) or "BardErrorInfo" not in type_url:
            continue
        if isinstance(value, list):
            if value:
                normalized = _normalize_error_code(value[0])
                if isinstance(normalized, int) and normalized != 0:
                    bard_code = normalized
            if len(value) > 2 and isinstance(value[2], str):
                user_visible_message = value[2].strip()
        break
    reset_time = _find_reset_time(status)
    return RpcErrorInfo(
        rpcid=rpcid,
        grpc_code=grpc_code,
        status_message=status_message,
        bard_code=bard_code,
        user_visible_message=user_visible_message,
        reset_time=reset_time,
        details=details,
    )


def parse_batchexecute_executor_error(part: Any) -> RpcErrorInfo | None:
    """Parse a live ``er`` batch-executor error frame."""
    if not isinstance(part, list) or not part or part[0] != "er":
        return None
    data = part[2] if len(part) > 2 and isinstance(part[2], str) else ""
    suffix = f" [{data}]" if data else ""
    code = (
        part[9]
        if len(part) > 9 and isinstance(part[9], int) and not isinstance(part[9], bool)
        else 0
    )
    return RpcErrorInfo(
        grpc_code=code,
        status_message=f"RPC executor service threw an error{suffix}!",
    )


def rpc_error_detail(response_text: str, target_id: str) -> str | None:
    """Return a formatted error detail for a batchexecute target, if present."""

    error = get_batchexecute_error(response_text, target_id)
    return format_rpc_error_detail(error) if error is not None else None


def get_batchexecute_error(response_text: str, target_id: str) -> RpcErrorInfo | None:
    """Return the structured error for a target RPC part, or ``None`` if no error."""
    try:
        parts = extract_json_from_response(response_text)
    except Exception:
        return None
    for part in parts:
        if not isinstance(part, list) or len(part) < 2 or part[0] != "wrb.fr":
            continue
        if part[1] != target_id:
            continue
        body = part[2] if len(part) > 2 else None
        return None if body is not None else parse_batchexecute_error(part)
    return None


def format_rpc_error_detail(error: RpcErrorInfo) -> str:
    """Format a structured batchexecute error for Python APIError messages."""
    detail = error.message
    if error.grpc_code == 7 and not error.status_message and not error.user_visible_message:
        detail = "Permission denied."
    code = error.code
    if code is not None and str(code) not in detail:
        detail += f" (code {code})"
    return detail


def raise_batchexecute_error(error: RpcErrorInfo) -> None:
    """Raise the matching Python exception for a live batchexecute RPC error."""
    detail = format_rpc_error_detail(error)
    if error.is_unauthenticated:
        raise AuthError(f"RPC {error.rpcid or 'unknown'} authentication failed: {detail}")
    _raise_generation_error(
        error.bard_code if error.bard_code not in (None, 0) else error.grpc_code,
        detail,
        reset_time=error.reset_time,
        code_name=str(error.bard_code) if error.bard_code not in (None, 0) else "",
    )
    raise APIError(detail)
