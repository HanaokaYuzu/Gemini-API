"""Offline tests for the managed-skills replacement for deprecated Gems."""

import io
import json
import unittest
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import Response

from gemini_webapi import GeminiClient
from gemini_webapi.components.skill_mixin import _skill_upload_url
from gemini_webapi.constants import GRPC, AccountStatus
from gemini_webapi.exceptions import APIError, AuthError
from gemini_webapi.types import Skill, SkillJar


def _rpc_response(rpcid: GRPC, body: object) -> MagicMock:
    response = MagicMock(spec=Response)
    response.status_code = 200
    response.text = json.dumps([[None, rpcid, json.dumps(body), None, None, None, "generic"]])
    return response


def _skill_markdown(archive: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        return zf.read("SKILL.md").decode("utf-8")


class TestSkillMixin(unittest.IsolatedAsyncioTestCase):
    def test_skill_upload_url_matches_web_config(self):
        fallback = "https://contribution.usercontent.google.com/upload?upload_schema=agent_skills"
        assert _skill_upload_url("https://push.clients6.google.com/upload/") == fallback
        assert _skill_upload_url(None) == fallback
        assert (
            _skill_upload_url("https://contribution-qw.usercontent.google.com/")
            == "https://contribution-qw.usercontent.google.com/upload?upload_schema=agent_skills"
        )
        assert (
            _skill_upload_url("https://contribution-rt.usercontent.google.com/x")
            == "https://contribution-rt.usercontent.google.com/upload?upload_schema=agent_skills"
        )
        assert _skill_upload_url("https://contribution-other.usercontent.google.com/") == fallback

    async def test_fetch_skills_parses_list_and_uses_live_rpc(self):
        body = [[["skill_1", "My Skill", "Description", "Instructions", True]]]
        batch = AsyncMock(return_value=_rpc_response(GRPC.LIST_MANAGED_SKILLS, body))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            skills = await client.fetch_skills()

        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.LIST_MANAGED_SKILLS
        assert payloads[0].payload == "[]"
        assert len(skills) == 1
        skill = skills.get(name="My Skill")
        assert skill is not None
        assert skill.id == "skill_1"
        assert skill.description == "Description"
        assert skill.instructions == "Instructions"
        assert skill.enabled is True
        assert client.skills["skill_1"] is skill

    async def test_create_skill_uploads_archive_and_uses_smuxte(self):
        upload = AsyncMock(return_value="/contrib_service/uploads/agent_skills/path")
        batch = AsyncMock(return_value=_rpc_response(GRPC.CREATE_OR_UPDATE_SKILL, ["skill_new"]))
        client = GeminiClient()
        with (
            patch.object(GeminiClient, "_upload_skill_archive", upload),
            patch.object(GeminiClient, "_batch_execute", batch),
        ):
            created = await client.create_skill("Test Skill", "Desc", "Instr")

        assert upload.await_args is not None
        filename, archive = upload.await_args.args
        assert filename == "test-skill.zip"
        markdown = _skill_markdown(archive)
        assert "name: test-skill" in markdown
        assert "description: Desc" in markdown
        assert "Instr" in markdown
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.CREATE_OR_UPDATE_SKILL
        assert json.loads(payloads[0].payload) == [
            "/contrib_service/uploads/agent_skills/path",
            None,
            3,
            1,
        ]
        assert created.id == "skill_new"
        assert created.name == "test-skill"
        assert created.description == "Desc"
        assert created.instructions == "Instr"
        assert created.enabled is True

    async def test_update_skill_uploads_new_archive_and_keeps_skill_id(self):
        upload = AsyncMock(return_value="/contrib_service/uploads/agent_skills/updated")
        batch = AsyncMock(return_value=_rpc_response(GRPC.CREATE_OR_UPDATE_SKILL, ["skill_1"]))
        client = GeminiClient()
        skill = Skill(
            id="skill_1",
            name="my-skill",
            description="Old",
            instructions="Old instructions",
            enabled=True,
        )
        with (
            patch.object(GeminiClient, "_upload_skill_archive", upload),
            patch.object(GeminiClient, "_batch_execute", batch),
        ):
            updated = await client.update_skill(skill, instructions="New instructions")

        assert upload.await_args is not None
        filename, archive = upload.await_args.args
        assert filename == "my-skill.zip"
        markdown = _skill_markdown(archive)
        assert "name: my-skill" in markdown
        assert "description: Old" in markdown
        assert "New instructions" in markdown
        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.CREATE_OR_UPDATE_SKILL
        assert json.loads(payloads[0].payload) == [
            "/contrib_service/uploads/agent_skills/updated",
            "skill_1",
            2,
            1,
        ]
        assert updated.id == "skill_1"
        assert updated.instructions == "New instructions"

    async def test_set_skill_enabled_uses_smuxte_with_empty_archive_path(self):
        batch = AsyncMock(return_value=_rpc_response(GRPC.CREATE_OR_UPDATE_SKILL, ["skill_1"]))
        client = GeminiClient()
        skill = Skill(id="skill_1", name="my-skill", enabled=True)
        with patch.object(GeminiClient, "_batch_execute", batch):
            updated = await client.set_skill_enabled(skill, False)

        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.CREATE_OR_UPDATE_SKILL
        assert json.loads(payloads[0].payload) == ["", "skill_1", 2, 0]
        assert updated.enabled is False

    async def test_delete_skill_uses_live_rpc(self):
        batch = AsyncMock(return_value=_rpc_response(GRPC.DELETE_MANAGED_SKILL, []))
        client = GeminiClient()
        with patch.object(GeminiClient, "_batch_execute", batch):
            await client.delete_skill("skill_1")

        payloads = batch.call_args.args[0]
        assert payloads[0].rpcid == GRPC.DELETE_MANAGED_SKILL
        assert json.loads(payloads[0].payload) == ["skill_1"]

    async def test_delete_skill_raises_and_keeps_cache_when_rpc_rejected(self):
        refused = MagicMock(spec=Response)
        refused.status_code = 200
        refused.text = json.dumps([[None, GRPC.DELETE_MANAGED_SKILL, None, None, None, [7]]])
        client = GeminiClient()
        skill = Skill(id="skill_1", name="my-skill")
        client._skills = SkillJar([(skill.id, skill)])
        with patch.object(GeminiClient, "_batch_execute", AsyncMock(return_value=refused)):
            raised = None
            try:
                await client.delete_skill(skill)
            except APIError as exc:
                raised = exc

        assert raised is not None
        assert skill.id in client.skills

    async def test_upload_skill_rejects_untrusted_upload_url(self):
        start = MagicMock(spec=Response)
        start.status_code = 200
        start.headers = {"x-goog-upload-url": "https://evil.example/upload"}
        client = GeminiClient()
        session = MagicMock()
        session.post = AsyncMock(return_value=start)
        client.client = session
        with patch.object(GeminiClient, "_live_client", session):
            raised = None
            try:
                await client._upload_skill_archive("my-skill.zip", b"PK")
            except APIError as exc:
                raised = exc

        assert raised is not None
        assert session.post.await_count == 1

    async def test_skill_upload_auth_status_marks_unauthenticated(self):
        start_response = MagicMock(spec=Response)
        start_response.status_code = 401
        client = GeminiClient()
        session = MagicMock()
        session.post = AsyncMock(return_value=start_response)
        client.client = session
        raised: AuthError | None = None
        try:
            await client._upload_skill_archive("my-skill.zip", b"PK")
        except AuthError as exc:
            raised = exc
        assert raised is not None
        assert "401" in str(raised)
        assert client.account_status == AccountStatus.UNAUTHENTICATED

        start_response = MagicMock(spec=Response)
        start_response.status_code = 200
        start_response.headers = {
            "x-goog-upload-url": "https://contribution.usercontent.google.com/upload/next"
        }
        finalize_response = MagicMock(spec=Response)
        finalize_response.status_code = 403
        client = GeminiClient()
        session = MagicMock()
        session.post = AsyncMock(side_effect=[start_response, finalize_response])
        client.client = session
        raised_api: APIError | None = None
        try:
            await client._upload_skill_archive("my-skill.zip", b"PK")
        except APIError as exc:
            raised_api = exc
        assert raised_api is not None
        assert raised_api.status_code == 403
        assert client.account_status == AccountStatus.AVAILABLE
