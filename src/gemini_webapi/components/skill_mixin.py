"""Skills API for the Gemini web app.

Gemini replaced Gems with managed Skills. The web app stores each skill as a
``SKILL.md`` archive uploaded to the agent-skills contribution endpoint, then
registers or updates it through ``batchexecute``.

Payloads are the JSPB JSON arrays the frontend sends through ``batchexecute``.
"""

import contextlib
import io
import re
import unicodedata
import zipfile
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

import msgspec

from gemini_webapi.constants import GRPC, Endpoint, Headers
from gemini_webapi.exceptions import APIError, AuthError
from gemini_webapi.types import RPCData, Skill, SkillJar
from gemini_webapi.utils import extract_json_from_response, get_nested_value

if TYPE_CHECKING:
    from curl_cffi.requests import AsyncSession, Response

_SKILL_SLUG_INVALID_RE = re.compile(r"[^a-z0-9]+")
_SKILL_UPLOAD_HOST_SUFFIXES = ("google.com", "googleusercontent.com")
_SKILL_UPLOAD_ALT_HOSTS = (
    "contribution-qw.usercontent.google.com",
    "contribution-rt.usercontent.google.com",
)


def _skill_upload_url(upload_base_url: str | None) -> str:
    """Resolve the skill upload URL the way the web client does."""
    base = upload_base_url or ""
    for host in _SKILL_UPLOAD_ALT_HOSTS:
        if base.startswith(f"https://{host}/"):
            return f"https://{host}/upload?upload_schema=agent_skills"
    return f"{Endpoint.SKILL_UPLOAD}?upload_schema=agent_skills"


def _validated_skill_upload_url(upload_url: str) -> str:
    url = urljoin(Endpoint.SKILL_UPLOAD, upload_url)
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not any(
        host == suffix or host.endswith(f".{suffix}") for suffix in _SKILL_UPLOAD_HOST_SUFFIXES
    ):
        raise APIError(f"Skill upload returned an untrusted upload URL: {upload_url}")
    return url


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _skill_slug(name: str) -> str:
    """Normalize a skill name the way the web editor does."""
    normalized = unicodedata.normalize("NFKD", name.strip().lower())
    normalized = normalized.replace("\u0111", "d")
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = _SKILL_SLUG_INVALID_RE.sub("-", normalized).strip("-")
    return slug or "skill"


def _skill_description_lines(description: str) -> list[str]:
    if not description:
        return ['description: ""']
    needs_block = (
        "\n" in description
        or description != description.strip()
        or any(ch in description for ch in ":#{}[]&*!|>'\"%@`")
    )
    if needs_block:
        lines = ["description: |-"]
        lines.extend(f"  {line}" if line else "" for line in description.splitlines())
        return lines
    return [f"description: {description}"]


def _skill_markdown(slug: str, description: str, instructions: str) -> str:
    lines = ["---", f"name: {slug}", *_skill_description_lines(description), "---"]
    if instructions:
        lines.append(instructions.rstrip("\n"))
    return "\n".join(lines) + "\n"


def _skill_archive(markdown: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("SKILL.md", markdown.encode("utf-8"))
    return buffer.getvalue()


def _extract_skill_id(body: Any) -> str | None:
    if isinstance(body, str) and body:
        return body
    if isinstance(body, list):
        for item in body:
            if found := _extract_skill_id(item):
                return found
    return None


def _parse_skill(data: Any) -> Skill | None:
    """Convert one JSPB managed-skill array into a :class:`Skill`."""
    if not isinstance(data, list) or not data:
        return None
    skill_id = get_nested_value(data, [0])
    if not isinstance(skill_id, str) or not skill_id:
        return None
    name = get_nested_value(data, [1], "") or skill_id
    description = get_nested_value(data, [2])
    instructions = get_nested_value(data, [3]) or get_nested_value(data, [7])
    enabled = get_nested_value(data, [4])
    version_id = get_nested_value(data, [13])
    drive_id = get_nested_value(data, [11])
    origin = get_nested_value(data, [15], 0)
    is_draft = bool(get_nested_value(data, [10], False))
    return Skill(
        id=skill_id,
        name=str(name),
        description=description if isinstance(description, str) else None,
        instructions=instructions if isinstance(instructions, str) else None,
        enabled=bool(enabled) if enabled is not None else True,
        version_id=version_id if isinstance(version_id, str) else None,
        drive_id=drive_id if isinstance(drive_id, str) else None,
        origin=origin if isinstance(origin, int) else 0,
        is_draft=is_draft,
    )


def _extract_skills(body: Any) -> list[Skill]:
    """Extract repeated skill messages from a list/get RPC body."""
    skills: list[Skill] = []
    if not isinstance(body, list) or not body:
        return skills
    field1 = body[0]
    if not isinstance(field1, list):
        return skills
    candidates = field1 if field1 and isinstance(field1[0], list) else [field1]
    for item in candidates:
        if skill := _parse_skill(item):
            skills.append(skill)
    return skills


class SkillMixin:
    """Mixin providing managed-skills CRUD for :class:`GeminiClient`."""

    if TYPE_CHECKING:
        language: str
        push_id: str
        client_pctx: str | None
        skill_push_id: str | None
        upload_base_url: str | None

        @property
        def _live_client(self) -> "AsyncSession": ...

        async def _batch_execute(
            self,
            payloads: list[RPCData],
            source_path: str = "/app",
            close_on_error: bool = True,
            **kwargs,
        ) -> "Response": ...

        def _check_account_status(self, raise_error: bool = False) -> bool: ...

        def _mark_unauthenticated(self) -> None: ...

        def _parse_rpc_results(self, response_text: str, target_id: str) -> Any: ...

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._skills: SkillJar | None = None

    @property
    def skills(self) -> SkillJar:
        """Cached managed skills, available after ``fetch_skills()``."""
        if self._skills is None:
            raise RuntimeError("Skills not fetched yet. Call `GeminiClient.fetch_skills()` first.")
        return self._skills

    async def fetch_skills(self, **kwargs) -> SkillJar:
        """Fetch managed skills from the web endpoint."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [RPCData(rpcid=GRPC.LIST_MANAGED_SKILLS, payload="[]")],
            **kwargs,
        )
        skills: list[Skill] = []
        bodies = list(self._parse_rpc_results(response.text, GRPC.LIST_MANAGED_SKILLS))
        if not bodies:
            raise APIError("Failed to fetch skills. Unexpected response structure.")
        for body in bodies:
            skills.extend(_extract_skills(body))
        self._skills = SkillJar((skill.id, skill) for skill in skills)
        return self._skills

    async def fetch_recommended_skills(self, **kwargs) -> list[Skill]:
        """Fetch recommended skills shown by the web UI."""
        self._check_account_status(raise_error=True)
        response = await self._batch_execute(
            [RPCData(rpcid=GRPC.LIST_RECOMMENDED_SKILLS, payload="[]")],
            **kwargs,
        )
        skills: list[Skill] = []
        for body in self._parse_rpc_results(response.text, GRPC.LIST_RECOMMENDED_SKILLS):
            skills.extend(_extract_skills(body))
        return skills

    async def add_recommended_skill(self, skill: Skill | str, **kwargs) -> Skill | None:
        """Add a recommended skill to the account's managed skills."""
        self._check_account_status(raise_error=True)
        skill_id = skill.id if isinstance(skill, Skill) else skill
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.ADD_RECOMMENDED_SKILL,
                    payload=msgspec.json.encode([skill_id]).decode("utf-8"),
                )
            ],
            **kwargs,
        )
        for body in self._parse_rpc_results(response.text, GRPC.ADD_RECOMMENDED_SKILL):
            if skills := _extract_skills(body):
                added = skills[0]
                if self._skills is not None:
                    self._skills[added.id] = added
                return added
        return None

    def _skill_upload_headers(self) -> dict[str, str]:
        headers = {
            **Headers.REFERER.value,
            "X-Tenant-Id": "agent_skills",
            "Push-ID": self.skill_push_id or self.push_id,
        }
        if self.client_pctx:
            headers["X-Client-Pctx"] = self.client_pctx
        return headers

    async def _upload_skill_archive(self, filename: str, archive: bytes) -> str:
        """Upload a skill archive and return its contribution path."""
        start = await self._live_client.post(
            _skill_upload_url(self.upload_base_url),
            headers={
                **self._skill_upload_headers(),
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(archive)),
                "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            },
            data=f"File name: {filename}",
        )
        if start.status_code != 200:
            if start.status_code == 401:
                self._mark_unauthenticated()
                raise AuthError(
                    f"Skill upload authentication failed with status {start.status_code}"
                )
            raise APIError(
                f"Skill upload start failed with status {start.status_code}",
                status_code=start.status_code,
                response=start,
            )
        upload_url = start.headers.get("x-goog-upload-url")
        if not upload_url:
            raise APIError(
                "Skill upload start did not return an upload URL.",
                response=start,
            )
        finalize = await self._live_client.post(
            _validated_skill_upload_url(upload_url),
            headers={
                **self._skill_upload_headers(),
                "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
                "X-Goog-Upload-Command": "upload, finalize",
                "X-Goog-Upload-Offset": "0",
            },
            data=archive,
        )
        if finalize.status_code != 200:
            if finalize.status_code == 401:
                self._mark_unauthenticated()
                raise AuthError(
                    f"Skill archive upload authentication failed with status {finalize.status_code}"
                )
            raise APIError(
                f"Skill archive upload failed with status {finalize.status_code}",
                status_code=finalize.status_code,
                response=finalize,
            )
        if path := (finalize.text or "").strip():
            return path
        raise APIError(
            "Skill archive upload returned an empty path.",
            response=finalize,
        )

    async def _create_or_update_skill_rpc(
        self,
        archive_path: str,
        skill_id: str | None,
        *,
        create: bool,
        enabled: bool,
        **kwargs,
    ) -> str:
        payload = msgspec.json.encode(
            [archive_path, skill_id, 3 if create else 2, 1 if enabled else 0]
        ).decode("utf-8")
        response = await self._batch_execute(
            [RPCData(rpcid=GRPC.CREATE_OR_UPDATE_SKILL, payload=payload)],
            **kwargs,
        )
        for body in self._parse_rpc_results(response.text, GRPC.CREATE_OR_UPDATE_SKILL):
            if resolved := _extract_skill_id(body):
                return resolved
        error_code = None
        error_message = None
        with contextlib.suppress(Exception):
            for part in extract_json_from_response(response.text):
                if get_nested_value(part, [1]) != GRPC.CREATE_OR_UPDATE_SKILL:
                    continue
                error_code = get_nested_value(part, [5, 2, 0, 1, 0])
                error_message = get_nested_value(part, [5, 2, 0, 1, 2])
                if error_message:
                    break
        detail = f": {error_message}" if error_message else ""
        if error_code is not None:
            detail += f" (code {error_code})"
        raise APIError(
            f"Failed to create or update skill{detail}",
            response=response,
        )

    async def get_skill(self, skill_id: str) -> Skill | None:
        """Fetch a managed skill by id."""
        self._check_account_status(raise_error=True)
        skills = await self.fetch_skills()
        return skills.get(id=skill_id)

    async def create_skill(
        self,
        name: str,
        description: str = "",
        instructions: str = "",
        enabled: bool = True,
        **kwargs,
    ) -> Skill:
        """Create a managed skill from a ``SKILL.md`` archive."""
        self._check_account_status(raise_error=True)
        slug = _skill_slug(name)
        markdown = _skill_markdown(slug, description, instructions)
        archive_path = await self._upload_skill_archive(f"{slug}.zip", _skill_archive(markdown))
        skill_id = await self._create_or_update_skill_rpc(
            archive_path,
            None,
            create=True,
            enabled=enabled,
            **kwargs,
        )
        created = Skill(
            id=skill_id,
            name=slug,
            description=description or None,
            instructions=instructions or None,
            enabled=enabled,
        )
        if self._skills is not None:
            self._skills[created.id] = created
        return created

    async def update_skill(
        self,
        skill: Skill | str,
        name: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
        enabled: bool | None = None,
        **kwargs,
    ) -> Skill:
        """Update a managed skill's content and metadata via ``SMuXte``."""
        self._check_account_status(raise_error=True)
        skill_id = skill.id if isinstance(skill, Skill) else skill
        current = (
            skill
            if isinstance(skill, Skill)
            else (self._skills.get(id=skill_id) if self._skills else None)
        )
        if current is None:
            current = await self.get_skill(skill_id)
        final_name = name if name is not None else (current.name if current else "")
        final_desc = (
            description
            if description is not None
            else (current.description or "" if current else "")
        )
        final_instructions = (
            instructions
            if instructions is not None
            else (current.instructions or "" if current else "")
        )
        final_enabled = enabled if enabled is not None else (current.enabled if current else True)
        if not final_name:
            raise APIError("Cannot update skill without a name.")
        slug = _skill_slug(final_name)
        markdown = _skill_markdown(slug, final_desc, final_instructions)
        archive_path = await self._upload_skill_archive(f"{slug}.zip", _skill_archive(markdown))
        resolved_id = await self._create_or_update_skill_rpc(
            archive_path,
            skill_id,
            create=False,
            enabled=final_enabled,
            **kwargs,
        )
        if current is not None:
            updated = current.model_copy(
                update={
                    "id": resolved_id,
                    "name": slug,
                    "description": final_desc or None,
                    "instructions": final_instructions or None,
                    "enabled": final_enabled,
                }
            )
        else:
            updated = Skill(
                id=resolved_id,
                name=slug,
                description=final_desc or None,
                instructions=final_instructions or None,
                enabled=final_enabled,
            )
        if self._skills is not None:
            self._skills[updated.id] = updated
        return updated

    async def delete_skill(self, skill: Skill | str, **kwargs) -> None:
        """Delete a managed skill."""
        self._check_account_status(raise_error=True)
        skill_id = skill.id if isinstance(skill, Skill) else skill
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.DELETE_MANAGED_SKILL,
                    payload=msgspec.json.encode([skill_id]).decode("utf-8"),
                )
            ],
            **kwargs,
        )
        if not list(self._parse_rpc_results(response.text, GRPC.DELETE_MANAGED_SKILL)):
            raise APIError("Failed to delete skill.", response=response)
        if self._skills is not None and skill_id in self._skills:
            del self._skills[skill_id]

    async def set_skill_enabled(self, skill: Skill | str, enabled: bool, **kwargs) -> Skill:
        """Enable or disable a managed skill."""
        self._check_account_status(raise_error=True)
        skill_id = skill.id if isinstance(skill, Skill) else skill
        resolved_id = await self._create_or_update_skill_rpc(
            "",
            skill_id,
            create=False,
            enabled=enabled,
            **kwargs,
        )
        current = (
            skill
            if isinstance(skill, Skill)
            else (self._skills.get(id=skill_id) if self._skills else None)
        )
        if current is None:
            current = await self.get_skill(skill_id)
        if current is None:
            raise APIError("Failed to update skill state.")
        updated = current.model_copy(update={"id": resolved_id, "enabled": enabled})
        if self._skills is not None:
            self._skills[updated.id] = updated
        return updated
