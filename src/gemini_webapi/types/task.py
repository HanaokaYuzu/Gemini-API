from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from gemini_webapi.utils.parsing import get_nested_value

_ISO_FRACTION_RE = re.compile(r"\.(\d{6})\d+")


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse a task/progress timestamp (microseconds or seconds epoch)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        # Task progress uses microsecond epochs; goal timestamps use structured
        # timestamp values.
        if number > 1e14:
            number /= 1_000_000.0
        elif number > 1e11:
            number /= 1000.0
        try:
            return datetime.fromtimestamp(number, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value:
        try:
            text = value
            if text.endswith("Z"):
                text = f"{text.removesuffix('Z')}+00:00"
            text = _ISO_FRACTION_RE.sub(r".\1", text)
            parsed = datetime.fromisoformat(text)
            return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            return None
    if isinstance(value, list) and value and all(isinstance(v, (int, float)) for v in value[:2]):
        seconds = float(value[0])
        nanos = float(value[1]) if len(value) > 1 else 0.0
        try:
            return datetime.fromtimestamp(seconds + nanos / 1e9, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    return None


class TaskProgressStep(BaseModel):
    """One actionable task-progress step."""

    kind: int | None = None
    title: str = ""


class TaskProgressEvent(BaseModel):
    """One task-progress event from candidate metadata."""

    steps: list[TaskProgressStep] = []
    summary: str = ""
    conversation_id: str = ""
    title: str = ""
    description: str = ""
    completed: bool = False
    response_id: str = ""
    response_text: str = ""
    timestamp: datetime | None = None


class TaskProgress(BaseModel):
    """Normalized progress data attached to a task answer."""

    events: list[TaskProgressEvent] = []

    @property
    def steps(self) -> list[str]:
        """Unique step titles in emission order."""
        seen: set[str] = set()
        titles: list[str] = []
        for event in self.events:
            for step in event.steps:
                if step.title and step.title not in seen:
                    seen.add(step.title)
                    titles.append(step.title)
        return titles

    @property
    def title(self) -> str:
        """Task/conversation title reported by the progress events."""
        return next((e.title for e in self.events if e.title), "")

    @property
    def description(self) -> str:
        """Latest task summary reported by the progress events."""
        for event in reversed(self.events):
            if event.description:
                return event.description
            if event.response_text:
                return event.response_text
        return ""

    @property
    def completed(self) -> bool:
        """Whether the final progress event reports completion."""
        return bool(self.events and self.events[-1].completed)

    @classmethod
    def from_candidate(cls, candidate_data: Any) -> TaskProgress | None:
        return cls.from_events(get_nested_value(candidate_data, [4]))

    @classmethod
    def from_stream_events(cls, events: list[dict[str, Any]]) -> TaskProgress | None:
        """Build progress from decoded processSession progress frames."""
        if not events:
            return None
        parsed: list[TaskProgressEvent] = []
        for item in events:
            if not isinstance(item, dict):
                continue
            steps = [
                TaskProgressStep(
                    kind=step.get("kind") if isinstance(step.get("kind"), int) else None,
                    title=str(step.get("title") or ""),
                )
                for step in item.get("steps", [])
                if isinstance(step, dict)
            ]
            parsed.append(
                TaskProgressEvent(
                    steps=steps,
                    summary=str(item.get("summary") or ""),
                    conversation_id=str(item.get("conversation_id") or ""),
                    title=str(item.get("title") or ""),
                    description=str(item.get("description") or ""),
                    completed=bool(item.get("completed")),
                    response_id=str(item.get("response_id") or ""),
                    response_text=str(item.get("response_text") or ""),
                )
            )
        return cls(events=parsed) if parsed else None

    @classmethod
    def from_events(cls, raw: Any) -> TaskProgress | None:
        if not isinstance(raw, list) or not raw:
            return None
        events: list[TaskProgressEvent] = []
        for entry in raw:
            if not isinstance(entry, list):
                continue
            container = get_nested_value(entry, [12])
            if not isinstance(container, list):
                container = []
            steps: list[TaskProgressStep] = []
            raw_steps = get_nested_value(container, [2])
            if isinstance(raw_steps, list):
                for item in raw_steps:
                    if isinstance(item, list) and len(item) >= 3 and isinstance(item[2], str):
                        kind = item[1] if isinstance(item[1], int) else None
                        steps.append(TaskProgressStep(kind=kind, title=item[2]))
            result_ref = get_nested_value(container, [14])
            response_id = ""
            response_text = ""
            if isinstance(result_ref, list):
                response_id = (
                    result_ref[0] if len(result_ref) > 0 and isinstance(result_ref[0], str) else ""
                )
                response_text = (
                    result_ref[1] if len(result_ref) > 1 and isinstance(result_ref[1], str) else ""
                )
            cid_ref = get_nested_value(container, [4])
            conversation_id = (
                cid_ref[1]
                if isinstance(cid_ref, list) and len(cid_ref) > 1 and isinstance(cid_ref[1], str)
                else ""
            )
            events.append(
                TaskProgressEvent(
                    steps=steps,
                    summary=(get_nested_value(container, [3], "") or ""),
                    conversation_id=conversation_id,
                    title=(get_nested_value(container, [8], "") or ""),
                    description=(get_nested_value(container, [9], "") or ""),
                    completed=bool(get_nested_value(container, [13])),
                    response_id=response_id,
                    response_text=response_text,
                    timestamp=_parse_timestamp(get_nested_value(entry, [17])),
                )
            )
        return TaskProgress(events=events) if events else None


class RemySchedule(BaseModel):
    """A scheduled Remy Task."""

    id: str = ""
    title: str = ""
    enabled: bool = True
    schedule_spec: Any = None
    timezone: str = ""
    prompt: str = ""
    description: str = ""
    status: int | None = None
    human_schedule: str = ""
    raw: list[Any] = Field(default_factory=list, exclude=True, repr=False)

    @property
    def paused(self) -> bool:
        return self.status == 2 or not self.enabled

    @classmethod
    def from_rpc(cls, data: Any) -> RemySchedule | None:
        if not isinstance(data, list) or not data:
            return None
        if len(data) == 1 and isinstance(data[0], list):
            data = data[0]
        sid = get_nested_value(data, [0])
        if not isinstance(sid, str) or not sid:
            return None
        raw_enabled = get_nested_value(data, [2])
        raw_status = get_nested_value(data, [9])
        status = (
            raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
        )
        enabled = raw_enabled if isinstance(raw_enabled, bool) else status != 2
        return cls(
            id=sid,
            title=str(get_nested_value(data, [1], "") or ""),
            enabled=enabled,
            schedule_spec=get_nested_value(data, [3]),
            timezone=str(get_nested_value(data, [6], "") or ""),
            prompt=str(get_nested_value(data, [7], "") or ""),
            description=str(get_nested_value(data, [8], "") or ""),
            status=status,
            human_schedule=str(get_nested_value(data, [24], "") or ""),
            raw=list(data),
        )

    def update_payload(
        self,
        *,
        schedule_id: str | None = None,
        title: str | None = None,
        prompt: str | None = None,
        description: str | None = None,
        schedule_spec: Any = None,
        timezone: str | None = None,
        status: int | None = None,
        enabled: bool | None = None,
        human_schedule: str | None = None,
    ) -> list[Any]:
        """Build the schedule update array preserving unknown entries."""
        payload: list[Any] = list(self.raw[:25])
        while len(payload) < 25:
            payload.append(None)
        payload[0] = schedule_id if schedule_id is not None else self.id
        payload[1] = title if title is not None else self.title
        payload[2] = None
        payload[3] = schedule_spec if schedule_spec is not None else self.schedule_spec
        payload[6] = timezone if timezone is not None else self.timezone
        payload[7] = prompt if prompt is not None else self.prompt
        payload[8] = description if description is not None else self.description
        if status is None and enabled is not None:
            status = 1 if enabled else 2
        payload[9] = status if status is not None else self.status
        payload[24] = human_schedule if human_schedule is not None else self.human_schedule
        payload.append(1)
        return payload


class TaskGoal(BaseModel):
    """A Gemini Tasks / Remy goal."""

    cid: str = ""
    title: str = ""
    status: int | None = None
    source: str = ""
    prompt: str = ""
    description: str = ""
    updated_at: datetime | None = None
    created_at: datetime | None = None
    raw: list[Any] = Field(default_factory=list, exclude=True, repr=False)

    @classmethod
    def from_rpc(cls, data: Any) -> TaskGoal | None:
        if not isinstance(data, list) or not data:
            return None
        cid = get_nested_value(data, [0], "") or get_nested_value(data, [13], "")
        if not isinstance(cid, str) or not cid:
            return None
        status = get_nested_value(data, [2])
        return cls(
            cid=cid,
            title=str(get_nested_value(data, [1], "") or ""),
            status=status if isinstance(status, int) else None,
            source=str(get_nested_value(data, [4], "") or ""),
            prompt=str(get_nested_value(data, [6], "") or ""),
            description=str(get_nested_value(data, [15], "") or ""),
            updated_at=_parse_timestamp(get_nested_value(data, [9])),
            created_at=_parse_timestamp(get_nested_value(data, [17]))
            or _parse_timestamp(get_nested_value(data, [20])),
            raw=list(data),
        )
