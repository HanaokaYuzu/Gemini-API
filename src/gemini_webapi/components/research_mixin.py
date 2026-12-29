import asyncio
import secrets
import time
from collections.abc import Callable, Iterator
from textwrap import shorten
from typing import TYPE_CHECKING, Any, Optional

import msgspec

from gemini_webapi.constants import (
    AUTHUSER_HEADER,
    GOOGLE_DOCS_URL_PREFIX,
    GRPC,
    Endpoint,
    Headers,
)
from gemini_webapi.exceptions import (
    APIError,
    GeminiError,
    ModelInvalidError,
    TemporarilyBlockedError,
    TimeoutError,
    UsageLimitExceededError,
)
from gemini_webapi.types import (
    AvailableModel,
    DeepResearchDocument,
    DeepResearchPlan,
    DeepResearchResult,
    Notebook,
    RPCData,
)
from gemini_webapi.types.notebook import notebook_resource
from gemini_webapi.utils import (
    get_nested_value,
    logger,
)
from gemini_webapi.utils.authorization import build_sapisidhash_authorization
from gemini_webapi.utils.error_handling import rpc_error_detail
from gemini_webapi.utils.urls import authuser_app_path, with_authuser_query

if TYPE_CHECKING:
    from curl_cffi.requests import Response

    from gemini_webapi.client import ChatSession

from gemini_webapi.types import ModelOutput

_MIN_RESEARCH_POLL_INTERVAL = 10.0


def _has_report(output: "ModelOutput") -> bool:
    """Whether a turn carries a finished research report rather than an empty placeholder."""
    document = output.deep_research_document
    return bool(document and document.ready)


def _research_output_state(output: "ModelOutput | None") -> str:
    """Classify a chat read for deep research polling.

    Returns ``completed`` when the report is ready, ``running`` while Gemini still reports
    the research turn in progress, ``pending`` for a placeholder document without
    completion metadata, ``stopped`` when the turn ended without a report, and ``unknown``
    when no model output could be read.
    """
    if output is None:
        return "unknown"

    document = output.deep_research_document
    if document and document.ready:
        return "completed"

    candidate = output.candidates[output.chosen]
    status = candidate.completion_status
    if status == 1:
        return "running"
    if status is not None:
        return "stopped"
    # Fallback for outputs without completion metadata: an attached empty document is
    # a placeholder awaiting status confirmation, not a server-confirmed heartbeat.
    return "pending" if document is not None else "unknown"


class ResearchMixin:
    """Mixin class providing deep research workflow helpers."""

    if TYPE_CHECKING:
        # Provided by GeminiClient and ChatMixin, which are composed alongside this mixin
        timeout: float
        authuser: int
        obfuscated_gaia_id: str | None
        drive_api_key: str | None

        @property
        def cookies(self) -> Any: ...

        @property
        def _live_client(self) -> Any: ...

        def _check_account_status(self, raise_error: bool = False) -> bool: ...

        async def _batch_execute(
            self,
            payloads: list[RPCData],
            source_path: str | None = None,
            close_on_error: bool = True,
            **kwargs,
        ) -> "Response": ...

        def _parse_rpc_results(self, response_text: str, target_id: str) -> Iterator[Any]: ...

        def start_chat(self, **kwargs) -> "ChatSession": ...

        async def fetch_latest_chat_response(
            self,
            cid: str,
            limit: int = 5,
            match: Callable[[ModelOutput], bool] | None = None,
        ) -> ModelOutput | None: ...

    async def _collect_research_output(self, chat: "ChatSession", prompt: str) -> "ModelOutput":
        """Send one turn of the research conversation and return its output.

        Deep research is an ordinary multi-turn chat using `tool="deep_research"`, so the
        turn goes through `ChatSession.send_message` and inherits the account check,
        retries and `last_output` bookkeeping of the normal generation path.
        Only the recovery below is research-specific: a research turn can land server-side
        while the request itself fails, so the chat is re-read before the error surfaces.
        """
        recoverable_error: GeminiError | APIError | None = None
        try:
            output = await chat.send_message(prompt, tool="deep_research")
            # `generate_content` already assigned `chat.last_output`, advancing the session
            if output.deep_research_plan or (output.text or "").strip():
                return output
        except (UsageLimitExceededError, TimeoutError, ModelInvalidError, TemporarilyBlockedError):
            # Definitive failures - re-reading the chat cannot produce a turn that never ran
            raise
        except (GeminiError, APIError) as e:
            recoverable_error = e

        if chat.cid:
            fallback = await self.fetch_latest_chat_response(chat.cid)
            if fallback:
                chat.last_output = fallback
                return fallback

        if recoverable_error is not None:
            raise recoverable_error

        raise GeminiError(
            f"Gemini returned no usable output for deep research. chat.cid={chat.cid!r}"
        )

    async def create_deep_research_plan(
        self,
        prompt: str,
        chat: Optional["ChatSession"] = None,
        model: AvailableModel | str | None = None,
    ) -> DeepResearchPlan:
        """Send a deep research prompt and extract the plan Gemini proposes.

        Parameters
        ----------
        prompt: `str`
            Research topic or question.
        chat: `ChatSession`, optional
            Existing chat session to reuse.
        model: `AvailableModel | str`, optional
            Model to use for generation, by name or as a model from `list_models()`.
            Defaults to the account's default model.

        Returns
        -------
        :class:`DeepResearchPlan`
            The research plan with steps, title, and confirmation prompt.

        Raises
        ------
        `gemini_webapi.GeminiError`
            If the account is ineligible or no plan is returned.

        """
        if chat is None:
            chat = self.start_chat(model=model)

        # No preflight gate here: `generate_content()` already checks the account status for
        # every `tool="deep_research"` request.
        output = await self._collect_research_output(chat, prompt)

        plan = output.deep_research_plan
        if not plan:
            preview = shorten(output.text or "", width=1200)
            raise GeminiError(f"Gemini did not return a deep research plan. Preview: {preview!r}")

        plan.metadata = list(chat.metadata)
        plan.cid = chat.cid or plan.cid
        if not plan.confirm_prompt:
            plan.confirm_prompt = "Start research"
        if not plan.response_text:
            plan.response_text = output.text
        return plan

    async def start_deep_research(
        self,
        plan: DeepResearchPlan,
        chat: Optional["ChatSession"] = None,
        confirm_prompt: str | None = None,
    ) -> "ModelOutput":
        """Confirm and start a deep research plan.

        Parameters
        ----------
        plan: `DeepResearchPlan`
            Plan returned by ``create_deep_research_plan``.
        chat: `ChatSession`, optional
            Session that produced the plan. Pass it to continue the same conversation;
            omitted, an equivalent session is rebuilt from the plan's metadata.
        confirm_prompt: `str`, optional
            Override the default confirmation text.

        Returns
        -------
        :class:`ModelOutput`
            The model's initial response after starting research.

        """
        if chat is None:
            chat = self.start_chat(metadata=list(plan.metadata), cid=plan.cid)
        prompt = confirm_prompt or plan.confirm_prompt or "Start research"
        output = await self._collect_research_output(chat, prompt)

        # The task is created by this confirmation, so its turn is the first place a real
        # id could appear. Gemini has only ever sent a placeholder, but adopting it costs
        # nothing and keeps the plan complete should that change.
        if confirmed := output.deep_research_plan:
            if not plan.research_id and confirmed.research_id:
                plan.research_id = confirmed.research_id
            if not plan.title and confirmed.title:
                plan.title = confirmed.title

        # Keep the plan pointing at the newest turn of the conversation it now owns
        if chat.metadata:
            plan.metadata = list(chat.metadata)
        plan.cid = chat.cid or plan.cid

        return output

    async def fetch_deep_research_document(
        self, cid: str, limit: int = 10
    ) -> DeepResearchDocument | None:
        """Return the ready deep research report attached to a conversation, if any."""
        output = await self.fetch_latest_chat_response(cid, limit=limit, match=_has_report)
        if output and (document := output.deep_research_document) and document.ready:
            return document
        return None

    def _drive_authorization(self) -> str:
        user_identifier = f"{self.obfuscated_gaia_id} " if self.obfuscated_gaia_id else ""
        return build_sapisidhash_authorization(
            self.cookies,
            user_identifier=user_identifier,
        )

    async def _upload_document_to_drive(self, title: str, html_content: str) -> str:
        boundary = f"-------{secrets.randbelow(10**21):021d}"
        metadata = msgspec.json.encode(
            {
                "mimeType": "application/vnd.google-apps.document",
                "name": title,
            }
        ).decode("utf-8")
        body = (
            f"\r\n--{boundary}\r\n"
            "Content-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{metadata}"
            f"\r\n--{boundary}\r\n"
            "Content-Type: text/html; charset=UTF-8\r\n\r\n"
            f"{html_content}"
            f"\r\n--{boundary}--"
        )
        headers = {
            **Headers.DRIVE_UPLOAD.value,
            "Content-Type": f'multipart/related; boundary="{boundary}"',
            AUTHUSER_HEADER: str(self.authuser),
        }
        if authorization := self._drive_authorization():
            headers["Authorization"] = authorization
        params = {"uploadType": "multipart", "fields": "id"}
        if self.drive_api_key:
            params["key"] = self.drive_api_key
        response = await self._live_client.post(
            with_authuser_query(str(Endpoint.DRIVE_UPLOAD), self.authuser),
            params=params,
            headers=headers,
            data=body,
        )
        if not 200 <= response.status_code < 300:
            raise APIError(
                f"Failed to upload research report to Google Drive (HTTP {response.status_code})",
                status_code=response.status_code,
                response=response,
            )
        try:
            payload = msgspec.json.decode(response.text)
        except (msgspec.DecodeError, TypeError):
            payload = None
        document_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(document_id, str) or not document_id:
            raise APIError("Google Drive upload did not return a document id.", response=response)
        return document_id

    async def export_deep_research_to_notebook(
        self,
        cid: str,
        notebook: Notebook | str,
    ) -> str:
        """Export a finished Deep Research report into a Notebook as a source."""

        self._check_account_status(raise_error=True)
        resource = notebook_resource(notebook)
        if not resource:
            raise ValueError("A valid notebook id is required.")
        document = await self.fetch_deep_research_document(cid)
        if document is None:
            raise GeminiError(f"No finished deep research report found for chat {cid!r}.")
        title = (document.title or "Deep Research Report").strip() or "Deep Research Report"
        document_id = await self._upload_document_to_drive(title, document.to_html())
        document_url = f"{GOOGLE_DOCS_URL_PREFIX}/{document_id}"
        response = await self._batch_execute(
            [
                RPCData(
                    rpcid=GRPC.ADD_NOTEBOOK_SOURCE,
                    payload=msgspec.json.encode([resource, title, None, document_url]).decode(
                        "utf-8"
                    ),
                ),
            ],
            source_path=authuser_app_path(self.authuser, cid.removeprefix("c_")),
        )
        bodies = list(self._parse_rpc_results(response.text, GRPC.ADD_NOTEBOOK_SOURCE))
        for body in bodies:
            url = body
            if isinstance(body, list) and body:
                url = body[0]
            if isinstance(url, str) and url:
                return url
        detail = rpc_error_detail(response.text, GRPC.ADD_NOTEBOOK_SOURCE)
        message = f"Failed to add research report to notebook {resource!r}"
        if detail:
            message += f": {detail}"
        raise APIError(message, response=response)

    async def wait_for_deep_research(
        self,
        plan: DeepResearchPlan,
        poll_interval: float = 15.0,
        timeout: float | None = None,
    ) -> DeepResearchResult:
        """Poll the conversation until the research report appears.

        Progress is not reported through a task entity while the task runs: the task id
        holds the literal "agency-placeholder-task-id" and both task-listing RPCs stay
        empty throughout. The conversation turn itself still reports the research as
        in progress, so polling continues for as long as Gemini keeps reporting that
        state - even past ``timeout``. ``timeout`` only bounds how long the client keeps
        retrying after it can no longer confirm the server is still working. It defaults
        to the client's own ``timeout`` setting, matching the live web poll cadence of
        15 seconds per check.

        Parameters
        ----------
        plan: `DeepResearchPlan`
            Active research plan.
        poll_interval: `float`, optional
            Seconds between checks. Default 15, matching the live web. Values below 10
            are raised to 10 to match the live web's minimum poll gap.
        timeout: `float | None`, optional
            Seconds without a server-side "still running" response before giving up.
            Defaults to the client's ``timeout`` value.

        Returns
        -------
        :class:`DeepResearchResult`
            Result carrying the final output.

        """
        # Polling only needs the conversation id - the task runs server-side, detached from
        # any session, which is why the report survives leaving the chat.
        cid = plan.cid or get_nested_value(plan.metadata, [0], "")
        if not cid:
            raise GeminiError(
                "Cannot poll deep research: the plan carries no chat id. "
                "The research task may not have started successfully."
            )

        inactivity_timeout = self.timeout if timeout is None else timeout
        poll_interval = max(poll_interval, _MIN_RESEARCH_POLL_INTERVAL)
        start = time.time()
        last_active = start
        final_output: ModelOutput | None = None
        done = False

        while True:
            # The document's body stays empty until the research finishes, and the reply
            # text reads as a short notice either way, so a non-empty body is the only
            # completion signal. It can land on an earlier turn than the newest one, hence
            # the search rather than a plain "latest turn" read.
            final_output = await self.fetch_latest_chat_response(cid, limit=10, match=_has_report)
            now = time.time()
            state = _research_output_state(final_output)

            if state == "completed":
                done = True
                document = final_output.deep_research_document if final_output else None
                logger.debug(
                    f"Deep research [{cid}] completed: "
                    f"{len(document.content) if document else 0} chars"
                )
                break

            if state == "running":
                # Gemini still reports the research turn as in progress: treat every poll
                # as a server heartbeat so a long report is never abandoned mid-run.
                last_active = now
                logger.debug(
                    f"Deep research [{cid}] is still running server-side "
                    f"(elapsed {now - start:.0f}s); continuing to poll."
                )
            elif state == "stopped":
                logger.warning(
                    f"Deep research [{cid}] ended without producing a report "
                    f"(completion status={final_output.candidates[final_output.chosen].completion_status if final_output else None})."
                )
                break
            elif state == "pending":
                logger.debug(
                    f"Deep research [{cid}] placeholder waiting for status confirmation; "
                    f"retrying poll (elapsed {now - start:.0f}s)."
                )
            else:
                logger.debug(
                    f"Deep research [{cid}] state unavailable; retrying poll "
                    f"(elapsed {now - start:.0f}s)."
                )

            if (now - last_active) >= inactivity_timeout:
                logger.warning(
                    f"Deep research [{cid}] has had no confirmed server activity for "
                    f"{inactivity_timeout}s. The task may still be running server-side - "
                    "re-read the chat later with fetch_deep_research_document()."
                )
                break

            await asyncio.sleep(poll_interval)

        return DeepResearchResult(
            plan=plan,
            final_output=final_output,
            done=done,
        )

    async def deep_research(
        self,
        prompt: str,
        poll_interval: float = 15.0,
        timeout: float | None = None,
        model: AvailableModel | str | None = None,
        chat: Optional["ChatSession"] = None,
    ) -> DeepResearchResult:
        """Run a full deep research cycle: plan → confirm → wait → result.

        The plan and its confirmation are two turns of a single conversation, so both
        run on one `ChatSession`. To review or refine the plan between those turns, call
        `create_deep_research_plan()` and `start_deep_research()` separately with a chat
        session of your own instead.

        Parameters
        ----------
        prompt: `str`
            Research topic or question.
        poll_interval: `float`, optional
            Seconds between checks. Default 15, matching the live web (minimum 10).
        timeout: `float | None`, optional
            Seconds without a server-side "still running" response before giving up.
            Defaults to the client's ``timeout`` value. Polling continues while Gemini
            reports the research as running, even past this value.
        model: `AvailableModel | str`, optional
            Model to use, by name or as a model from `list_models()`. Ignored if `chat`
            is given, which carries its own model.
        chat: `ChatSession`, optional
            Existing session to run the research conversation in. Pass one to keep a
            reference to the conversation after this call returns.

        """
        if chat is None:
            chat = self.start_chat(model=model)

        plan = await self.create_deep_research_plan(prompt, chat=chat)
        start_output = await self.start_deep_research(plan, chat=chat)
        result = await self.wait_for_deep_research(
            plan,
            poll_interval=poll_interval,
            timeout=timeout,
        )
        result.start_output = start_output
        return result
