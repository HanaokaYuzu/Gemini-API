"""Command-line interface for gemini-webapi."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .client import GeminiClient
from .constants import COOKIE_1PSID, COOKIE_1PSIDTS, AccountStatus
from .exceptions import APIError, AuthError, GeminiError
from .types import GeneratedImage, Image, ModelOutput, Notebook, NotebookType, WebImage
from .utils import (
    load_cookies_file,
    load_netscape_cookies_file,
    save_cookies_file,
    save_netscape_cookies_file,
)
from .utils.logger import logger, set_log_level

_DOWNLOAD_HOST_SUFFIXES = ("google.com", "googleusercontent.com", "googleapis.com", "gstatic.com")


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _validated_download_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not any(
        host == suffix or host.endswith(f".{suffix}") for suffix in _DOWNLOAD_HOST_SUFFIXES
    ):
        raise ValueError("Download URL must be an HTTPS Google content URL.")
    return url


def _build_client(args: argparse.Namespace) -> tuple[GeminiClient, dict[str, str]]:
    try:
        if args.cookies_netscape:
            cookies = load_netscape_cookies_file(args.cookies_netscape)
        else:
            cookies = load_cookies_file(args.cookies_json)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if not cookies.get(COOKIE_1PSID):
        raise SystemExit(
            "Missing __Secure-1PSID. Export from browser via --cookies-json or --cookies-netscape."
        )
    if not cookies.get(COOKIE_1PSIDTS):
        logger.warning("__Secure-1PSIDTS not found.")
    if set(cookies) <= {COOKIE_1PSID, COOKIE_1PSIDTS}:
        logger.warning(
            "Only __Secure-1PSID/__Secure-1PSIDTS were provided; Google now requires the full "
            "Cookie header of a signed-in request."
        )

    client = GeminiClient(
        cookies=cookies,
        proxy=args.proxy,
        authuser=args.account_index,
        verify=not args.skip_verify,
    )
    return client, cookies


async def _init_client(args: argparse.Namespace) -> tuple[GeminiClient, dict[str, str]]:
    set_log_level("DEBUG" if args.verbose else "WARNING")
    client, file_cookies = _build_client(args)
    try:
        await client.init(
            timeout=getattr(args, "request_timeout", 300),
            auto_refresh=False,
            verbose=args.verbose,
        )
        return client, file_cookies
    except AuthError as exc:
        await client.close()
        raise SystemExit(
            f"Authentication failed: {exc}\nPlease re-export cookies from your browser."
        ) from exc


async def _cleanup(
    client: GeminiClient,
    args: argparse.Namespace,
    file_cookies: dict[str, str],
) -> None:
    try:
        if not args.no_persist:
            if args.cookies_netscape:
                save_netscape_cookies_file(
                    args.cookies_netscape,
                    file_cookies,
                    client.cookies,
                    verbose=args.verbose,
                )
            else:
                save_cookies_file(
                    args.cookies_json,
                    file_cookies,
                    client.cookies,
                    verbose=args.verbose,
                )
    except Exception as exc:
        logger.warning(f"Failed to persist cookies: {exc}")
    finally:
        await client.close()


def _print_images(output: ModelOutput | None) -> None:
    if not output or not output.images:
        return
    web = [image for image in output.images if isinstance(image, WebImage)]
    generated = [image for image in output.images if isinstance(image, GeneratedImage)]
    if web:
        print("\n---\nImages:")
        for image in web:
            print(f"  {image.url}  {image.title or ''}")
    if generated:
        print("\n---\nGenerated images:")
        for image in generated:
            print(f"  {image.url}")


def _print_task_progress(output: ModelOutput | None) -> None:
    progress = output.task_progress if output else None
    if progress is None:
        return
    print("\n---\nTask progress:")
    if progress.title:
        print(f"  Title: {progress.title}")
    if progress.description:
        print(f"  Summary: {progress.description}")
    if progress.steps:
        print("  Steps:")
        for step in progress.steps:
            print(f"    - {step}")
    print(f"  Completed: {'yes' if progress.completed else 'no'}")


def _print_chat_id(output: ModelOutput | None) -> None:
    if output and output.metadata and output.metadata[0]:
        print(f"\n---\nChat ID: {output.metadata[0]}")


def _write_or_print(text: str, output_file: str | None, saved_label: str) -> None:
    if output_file:
        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"{saved_label} to {output_file}")
    else:
        print(text)


async def _run_generation(
    args: argparse.Namespace,
    non_stream: Callable[[], Awaitable[ModelOutput]],
    stream: Callable[[], AsyncGenerator[ModelOutput, None]],
) -> ModelOutput | None:
    if args.no_stream:
        output = await non_stream()
        print(output.text)
        return output

    output: ModelOutput | None = None
    async for output in stream():
        if output.text_delta:
            print(output.text_delta, end="", flush=True)
    if output:
        print()
    return output


async def cmd_ask(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        files = [args.image] if getattr(args, "image", None) else None
        temporary = getattr(args, "temporary", False)
        task_mode = getattr(args, "task_mode", False)
        notebook = getattr(args, "notebook", None)
        if temporary and notebook:
            raise SystemExit("--notebook cannot be used with --temporary")
        output = await _run_generation(
            args,
            lambda: client.generate_content(
                args.prompt,
                files=files,
                model=args.model,
                temporary=temporary,
                task_mode=task_mode,
                notebook=notebook,
            ),
            lambda: client.generate_content_stream(
                args.prompt,
                files=files,
                model=args.model,
                temporary=temporary,
                task_mode=task_mode,
                notebook=notebook,
            ),
        )
        _print_images(output)
        _print_task_progress(output)
        _print_chat_id(output)
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_reply(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        temporary = getattr(args, "temporary", False)
        notebook = getattr(args, "notebook", None)
        if temporary and notebook:
            raise SystemExit("--notebook cannot be used with --temporary")
        latest = await client.fetch_latest_chat_response(args.chat_id)
        chat_kwargs: dict[str, object] = {"cid": args.chat_id, "model": args.model}
        if latest:
            chat_kwargs["metadata"] = list(latest.metadata)
            chat_kwargs["rcid"] = latest.rcid
        if notebook:
            chat_kwargs["notebook"] = notebook
        chat = client.start_chat(**chat_kwargs)
        task_mode = True if getattr(args, "task_mode", False) else None

        output = await _run_generation(
            args,
            lambda: chat.send_message(
                args.prompt,
                temporary=temporary,
                task_mode=task_mode,
            ),
            lambda: chat.send_message_stream(
                args.prompt,
                temporary=temporary,
                task_mode=task_mode,
            ),
        )
        _print_images(output)
        _print_task_progress(output)
        print(f"\n---\nChat ID: {args.chat_id}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_edit(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        files = [args.image] if getattr(args, "image", None) else None
        temporary = getattr(args, "temporary", False)
        notebook = getattr(args, "notebook", None)
        if temporary and notebook:
            raise SystemExit("--notebook cannot be used with --temporary")
        turn_index = getattr(args, "turn_index", None)
        chat_kwargs: dict[str, object] = {"cid": args.chat_id, "model": args.model}
        if notebook:
            chat_kwargs["notebook"] = notebook
        chat = client.start_chat(**chat_kwargs)
        output = await _run_generation(
            args,
            lambda: chat.edit_prompt(
                args.prompt,
                files=files,
                temporary=temporary,
                turn_index=turn_index,
            ),
            lambda: chat.edit_prompt_stream(
                args.prompt,
                files=files,
                temporary=temporary,
                turn_index=turn_index,
            ),
        )
        _print_images(output)
        _print_task_progress(output)
        print(f"\n---\nChat ID: {args.chat_id}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_image_edit(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        history = await client.read_chat(args.chat_id, limit=args.max_turns)
        images: list[GeneratedImage] = []
        if history:
            for turn in history.turns:
                if turn.role == "model" and turn.model_output:
                    images = [
                        image
                        for image in turn.model_output.images
                        if isinstance(image, GeneratedImage)
                    ]
                    if images:
                        break
        if not images:
            raise SystemExit(f"No generated image found for chat {args.chat_id}.")
        if args.image_index < 0 or args.image_index >= len(images):
            raise SystemExit(
                f"Image index {args.image_index} out of range; found {len(images)} image(s)."
            )
        output = await images[args.image_index].edit(args.prompt)
        if output.text:
            print(output.text)
        _print_images(output)
        print(f"\n---\nChat ID: {args.chat_id}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_quota(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        usage = await client.fetch_usage_info()
        if not usage:
            print("No usage information found.")
            return 0
        print(f"Tier: {usage.get('subscription_tier')}")
        for pool in usage.get("pools", []):
            label = pool.get("window") or pool.get("pool_type") or "?"
            percent = pool.get("usage_percentage")
            credits = pool.get("remaining_credits")
            resets_at = pool.get("window_refreshes_at")
            resets = f" (resets {resets_at})" if resets_at else ""
            print(f"  {label:<12} {percent}% used, {credits} credits left{resets}")
        if extra := client.extra_quota:
            state = "BLOCKED" if extra.get("is_blocked") else "ok"
            reset = extra.get("reset_time")
            suffix = f" (resets {reset})" if reset else ""
            print(f"Extra features: {state} ({extra.get('usage_percentage')}% used){suffix}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


def _print_goals(goals: Sequence[object]) -> None:
    if not goals:
        print("No task goals found.")
        return
    for goal in goals:
        updated = getattr(goal, "updated_at", None)
        updated_text = updated.isoformat() if updated is not None else ""
        print(
            f"{getattr(goal, 'cid', '')}  {getattr(goal, 'title', '')}  "
            f"status={getattr(goal, 'status', None)}  updated={updated_text}"
        )
        if prompt := getattr(goal, "prompt", ""):
            print(f"  prompt: {prompt}")


def _print_schedule(schedule: object | None) -> None:
    if schedule is None:
        print("No schedule found.")
        return
    state = "paused" if getattr(schedule, "paused", False) else "enabled"
    print(f"  ID: {getattr(schedule, 'id', '')}")
    print(f"  Title: {getattr(schedule, 'title', '')}")
    print(f"  Status: {state}")
    if human := getattr(schedule, "human_schedule", ""):
        print(f"  Schedule: {human}")
    if timezone := getattr(schedule, "timezone", ""):
        print(f"  Timezone: {timezone}")
    if description := getattr(schedule, "description", ""):
        print(f"  Description: {description}")
    if prompt := getattr(schedule, "prompt", ""):
        print(f"  Prompt: {prompt}")


async def cmd_tasks_list(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        _print_goals(await client.list_remy_goals())
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_search(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        _print_goals(await client.search_remy_goals(args.query))
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_goal(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        goal = await client.get_goal(args.chat_id)
        if goal is None:
            print("No task goal found.")
        else:
            _print_goals([goal])
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedules(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        schedules = await client.list_remy_schedules()
        if not schedules:
            print("No scheduled tasks found.")
            return 0
        for schedule in schedules:
            _print_schedule(schedule)
            print()
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedule_read(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        _print_schedule(await client.get_remy_schedule(args.schedule_id))
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedule_create(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        schedule_spec = None
        if args.schedule_spec:
            try:
                schedule_spec = json.loads(args.schedule_spec)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid --schedule-spec JSON: {exc}") from exc
        created = await client.create_remy_schedule(
            args.title,
            args.prompt,
            description=args.description,
            schedule_spec=schedule_spec,
            timezone=args.timezone,
        )
        _print_schedule(created)
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedule_pause(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        schedule = await client.get_remy_schedule(args.schedule_id)
        if schedule is None:
            raise SystemExit(f"No schedule found for {args.schedule_id}.")
        _print_schedule(await client.pause_remy_schedule(schedule))
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedule_resume(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        schedule = await client.get_remy_schedule(args.schedule_id)
        if schedule is None:
            raise SystemExit(f"No schedule found for {args.schedule_id}.")
        _print_schedule(await client.resume_remy_schedule(schedule))
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_tasks_schedule_delete(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        await client.delete_remy_schedule(args.schedule_id)
        print(f"Deleted schedule {args.schedule_id}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_research_send(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        chat = client.start_chat(model=args.model)
        plan = await client.create_deep_research_plan(prompt=args.prompt, chat=chat)
        if not plan.cid:
            raise SystemExit("Deep research failed: no chat ID.")

        await client.start_deep_research(plan=plan, chat=chat)

        print("Deep Research task submitted\n")
        if plan.title:
            print(f"  Title:   {plan.title}")
        if plan.eta_text:
            print(f"  ETA:     {plan.eta_text}")
        if plan.steps:
            print("  Steps:")
            for step in plan.steps:
                print(f"    - {step}")
        print(f"\n  Chat ID: {plan.cid}")
        print(f"\n  Use 'research check {plan.cid}' to check")
        print(f"  Use 'research get {plan.cid}' to fetch result")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_research_check(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        cid = args.chat_id
        document = await client.fetch_deep_research_document(cid)
        if document is None:
            latest = await client.fetch_latest_chat_response(cid)
            if latest is None:
                print("  Status: in progress (no response yet)")
            else:
                print("  Status: in progress (the report has not been attached yet)")
            return 0

        print("  Status: completed")
        print(f"  Title:  {document.title}")
        print(f"  Report: {len(document.content)} chars, {len(document.sources)} sources")
        print(f"\n  Use 'research get {cid}' for the full report.")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_research_get(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        cid = args.chat_id
        output = getattr(args, "output", None)
        requested_format = getattr(args, "format", None)
        document = await client.fetch_deep_research_document(cid)
        if document is not None:
            try:
                if output:
                    saved = document.export(output, format=requested_format)
                    print(f"Saved research result to {saved}")
                else:
                    print(document.export_text(requested_format or "md"), end="")
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            return 0

        if requested_format is not None and requested_format != "md":
            raise SystemExit(
                f"No finished deep research document available to export as {requested_format}."
            )
        if output and Path(output).suffix.lower() == ".json":
            raise SystemExit("No finished deep research document available to export as json.")
        latest = await client.fetch_latest_chat_response(cid)
        if latest is None:
            raise SystemExit(f"No response for chat {cid}. Research may still run.")
        _write_or_print(latest.text or "", output, "Saved research result")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_research_export_notebook(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        try:
            url = await client.export_deep_research_to_notebook(args.chat_id, args.notebook)
        except (ValueError, GeminiError, APIError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Exported research report to Notebook {args.notebook}: {url}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_models(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        items = client.list_models()
        if not items:
            print("No models found.")
            return 0

        name_w = max(len("Name"), max(len(model.model_name) for model in items))
        disp_w = max(len("Display"), max(len(model.display_name) for model in items))
        print(f"{'Name':<{name_w}}  {'Display':<{disp_w}}  ID")
        print("-" * (name_w + disp_w + 22))
        for model in items:
            mark = "" if model.is_available else "  (unavailable)"
            print(
                f"{model.model_name:<{name_w}}  {model.display_name:<{disp_w}}  "
                f"{model.model_id}{mark}"
            )
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_list(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        refresh = getattr(args, "refresh", False)
        notebook = getattr(args, "notebook", None)
        if getattr(args, "all", False):
            items = await client.fetch_all_chats(refresh=refresh, notebook=notebook)
        else:
            items = await client.list_chats(
                limit=getattr(args, "limit", None),
                refresh=refresh,
                notebook=notebook,
            )
        if not items:
            print("No chats found.")
            return 0

        id_w = max(len("ID"), max(len(chat.cid) for chat in items))
        title_w = max(len("Title"), max(len(chat.title[:50]) for chat in items))
        print(f"{'ID':<{id_w}}  {'Title':<{title_w}}  Updated")
        print("-" * (id_w + title_w + 12))
        for chat in items:
            timestamp = datetime.fromtimestamp(chat.timestamp).strftime("%Y-%m-%d %H:%M")
            print(f"{chat.cid:<{id_w}}  {chat.title[:50]:<{title_w}}  {timestamp}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_read(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        history = await client.read_chat(args.chat_id, limit=args.max_turns)
        if not history or not history.turns:
            print(f"No turns for chat {args.chat_id}")
            return 1
        lines = []
        if history.notebook:
            lines.extend((f"Notebook: {history.notebook}", ""))
        for index, turn in enumerate(history.turns, 1):
            lines.extend(
                (
                    f"--- message {index} ---",
                    f"[{turn.role.upper()}] {turn.text}",
                    "",
                )
            )
        _write_or_print("\n".join(lines), getattr(args, "output", None), "Saved chat")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


def _full_size_image_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host == "googleusercontent.com" or host.endswith(".googleusercontent.com"):
        last_segment = parsed.path.rsplit("/", 1)[-1]
        if "=" not in last_segment:
            return f"{url}=s2048"
    return url


async def cmd_download(args: argparse.Namespace) -> int:
    try:
        url = _validated_download_url(args.url)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    client, file_cookies = await _init_client(args)
    try:
        output = args.output
        if not output:
            url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
            output = f"gemini-{url_hash}.png"

        path = Path(output)
        image = Image(
            url=_full_size_image_url(url),
            proxy=args.proxy,
            client=client._live_client,
        )
        try:
            saved = await image.save(
                path=str(path.parent),
                filename=path.name,
                verbose=args.verbose,
            )
        except Exception as exc:
            raise SystemExit(f"Download failed: {exc}") from exc
        size_kb = Path(saved).stat().st_size / 1024
        print(f"Saved to {saved} ({size_kb:.1f} KB)")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_inspect(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        status = client.account_status
        print("=== Account Diagnostics ===\n")
        print(f"  Status:  {status.name} ({status.value})")
        print(f"           {status.description}")

        abuse = client.abuse_status
        if abuse is None:
            print("\n  Abuse status:  (not reported)")
        elif abuse.get("is_clean"):
            print("\n  Abuse status:  clean")
        else:
            print(
                f"\n  Abuse status:  FLAGGED code={abuse.get('status_code')} "
                f"signal={abuse.get('signal')}"
            )

        if status == AccountStatus.AVAILABLE:
            try:
                usage_limits = await client.fetch_usage_info()
            except Exception:
                usage_limits = None
            if usage_limits:
                print("\n  Usage limits:")
                print(f"    tier: {usage_limits.get('subscription_tier')}")
                for pool in usage_limits.get("pools", []):
                    label = pool.get("window") or pool.get("pool_type") or "?"
                    percent = pool.get("usage_percentage")
                    credits = pool.get("remaining_credits")
                    resets_at = pool.get("window_refreshes_at")
                    resets = f" (resets {resets_at})" if resets_at else ""
                    print(f"    {label:<12} {percent}% used, {credits} credits left{resets}")

        if extra := client.extra_quota:
            state = "BLOCKED" if extra.get("is_blocked") else "ok"
            usage = extra.get("usage_percentage")
            reset = extra.get("reset_time")
            suffix = f" (resets {reset})" if reset else ""
            print(f"\n  Extra features:  {state} ({usage!s}% used){suffix}")

        models = client.list_models() or []
        print(f"\n  Models discovered:  {len(models)}")
        for model in models:
            print(f"    {'*' if model.is_available else '-'} {model.model_name}")

        print()
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


def _print_notebook(notebook: Notebook) -> None:
    type_label = "study" if int(notebook.type) == int(NotebookType.STUDY) else "organize"
    memory = "on" if notebook.memory_enabled else "off"
    print(f"ID:           {notebook.id}")
    print(f"Title:        {notebook.title}")
    print(f"Type:         {type_label}")
    print(f"Memory:       {memory}")
    print(f"Emoji:        {notebook.emoji}")
    print(f"Instructions: {notebook.instructions or ''}")
    print(f"URL:          {notebook.url}")


async def cmd_notebooks_list(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        notebooks = await client.list_notebooks()
        if not notebooks:
            print("No notebooks found.")
            return 0
        id_w = max(len("ID"), max(len(item.id) for item in notebooks))
        title_w = max(len("Title"), max(len(item.title[:50]) for item in notebooks))
        print(f"{'ID':<{id_w}}  {'Type':<8}  {'Memory':<6}  {'Title':<{title_w}}")
        print("-" * (id_w + title_w + 22))
        for item in notebooks:
            type_label = "study" if int(item.type) == int(NotebookType.STUDY) else "organize"
            memory = "on" if item.memory_enabled else "off"
            print(f"{item.id:<{id_w}}  {type_label:<8}  {memory:<6}  {item.title[:50]:<{title_w}}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_get(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        notebook = await client.get_notebook(args.notebook)
        if notebook is None:
            raise SystemExit(f"Notebook {args.notebook} not found.")
        _print_notebook(notebook)
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_create(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        notebook_type = NotebookType.STUDY if args.type == "study" else NotebookType.ORGANIZE
        notebook = await client.create_notebook(args.title, type=notebook_type)
        print(f"Created notebook {notebook.id}: {notebook.title}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_update(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        memory = None
        if args.memory == "on":
            memory = True
        elif args.memory == "off":
            memory = False
        notebook = await client.update_notebook(
            args.notebook,
            title=args.title,
            instructions=args.instructions,
            memory_enabled=memory,
            emoji=args.emoji,
        )
        print(f"Updated notebook {notebook.id}: {notebook.title}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_delete(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        await client.delete_notebook(args.notebook)
        print(f"Deleted notebook {args.notebook}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_chats(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        if args.all:
            items = await client.fetch_all_chats(refresh=args.refresh, notebook=args.notebook)
        else:
            items = await client.list_chats(
                limit=args.limit, refresh=args.refresh, notebook=args.notebook
            )
        if not items:
            print("No chats found in this notebook.")
            return 0
        for chat in items:
            timestamp = datetime.fromtimestamp(chat.timestamp).strftime("%Y-%m-%d %H:%M")
            print(f"{chat.cid}  {chat.title}  ({timestamp})")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_attach(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        info = await client.attach_chat_to_notebook(args.chat_id, args.notebook)
        print(f"Moved chat {args.chat_id} into notebook {info.notebook if info else args.notebook}")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks_detach(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        await client.remove_chat_from_notebook(args.chat_id)
        print(f"Removed chat {args.chat_id} from its notebook")
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_notebooks(args: argparse.Namespace) -> int:
    commands = {
        "list": cmd_notebooks_list,
        "get": cmd_notebooks_get,
        "create": cmd_notebooks_create,
        "update": cmd_notebooks_update,
        "delete": cmd_notebooks_delete,
        "chats": cmd_notebooks_chats,
        "attach": cmd_notebooks_attach,
        "detach": cmd_notebooks_detach,
    }
    notebook_command = getattr(args, "notebooks_command", None)
    if isinstance(notebook_command, str) and (command := commands.get(notebook_command)):
        return await command(args)
    raise SystemExit("Usage: notebooks {list|get|create|update|delete|chats|attach|detach}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI for gemini-webapi")
    cookie_group = parser.add_mutually_exclusive_group(required=True)
    cookie_group.add_argument(
        "--cookies-json",
        help="Path to JSON cookie file",
    )
    cookie_group.add_argument(
        "--cookies-netscape",
        help="Path to Netscape cookies.txt file",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="Proxy URL",
    )
    parser.add_argument(
        "--account-index",
        type=int,
        default=0,
        help="Google account index (X-Goog-AuthUser)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name, alias or id (see the 'models' command). Defaults to the account's default",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not write updated cookies back",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300,
        help="Per-request HTTP timeout in seconds",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SSL certificate verification",
    )

    sub = parser.add_subparsers(dest="command")

    p_ask = sub.add_parser("ask", help="Single-turn question")
    p_ask.add_argument("prompt", help="Prompt text")
    p_ask.add_argument("--no-stream", action="store_true")
    p_ask.add_argument("--image", default=None)
    p_ask.add_argument(
        "--temporary",
        action="store_true",
        help="Do not save the chat in Gemini history",
    )
    p_ask.add_argument(
        "--task-mode",
        action="store_true",
        help="Run the prompt in Tasks mode with progress",
    )
    p_ask.add_argument(
        "--notebook",
        default=None,
        help="Run the prompt inside a Notebook (UUID, notebooks/<id>, or URL)",
    )

    p_reply = sub.add_parser("reply", help="Continue chat")
    p_reply.add_argument("chat_id", help="Chat ID (c_...)")
    p_reply.add_argument("prompt", help="Prompt text")
    p_reply.add_argument("--no-stream", action="store_true")
    p_reply.add_argument(
        "--temporary",
        action="store_true",
        help="Do not save the chat in Gemini history",
    )
    p_reply.add_argument(
        "--task-mode",
        action="store_true",
        help="Continue in Tasks mode with progress",
    )
    p_reply.add_argument(
        "--notebook",
        default=None,
        help="Notebook to associate with the continuation (auto-detected if omitted)",
    )

    p_edit = sub.add_parser("edit", help="Edit a user prompt and regenerate")
    p_edit.add_argument("chat_id", help="Chat ID (c_...)")
    p_edit.add_argument("prompt", help="Replacement prompt text")
    p_edit.add_argument("--image", default=None)
    p_edit.add_argument("--no-stream", action="store_true")
    p_edit.add_argument(
        "--turn-index",
        type=int,
        default=None,
        help="Chronological user prompt index (0 = oldest) to resolve its parent turn",
    )
    p_edit.add_argument(
        "--temporary",
        action="store_true",
        help="Do not save the chat in Gemini history",
    )
    p_edit.add_argument(
        "--notebook",
        default=None,
        help="Notebook to associate with the edited chat (auto-detected if omitted)",
    )

    p_image_edit = sub.add_parser("image-edit", help="Edit a generated image from a chat")
    p_image_edit.add_argument("chat_id", help="Chat ID (c_...)")
    p_image_edit.add_argument("prompt", help="Image edit instruction")
    p_image_edit.add_argument("--image-index", type=int, default=0)
    p_image_edit.add_argument("--max-turns", type=int, default=10)

    sub.add_parser("quota", help="Show usage pools and recovery windows")

    p_tasks = sub.add_parser("tasks", help="Tasks goals and schedules")
    tasks_sub = p_tasks.add_subparsers(dest="tasks_command")
    tasks_sub.add_parser("list", help="List task goals")
    p_tasks_search = tasks_sub.add_parser("search", help="Search task goals")
    p_tasks_search.add_argument("query")
    p_tasks_goal = tasks_sub.add_parser("goal", help="Fetch the task goal for a chat")
    p_tasks_goal.add_argument("chat_id")
    tasks_sub.add_parser("schedules", help="List scheduled tasks")
    p_schedule_read = tasks_sub.add_parser("schedule-read", help="Read a scheduled task")
    p_schedule_read.add_argument("schedule_id")
    p_schedule_create = tasks_sub.add_parser("schedule-create", help="Create a scheduled task")
    p_schedule_create.add_argument("title")
    p_schedule_create.add_argument("prompt")
    p_schedule_create.add_argument("--description", default="")
    p_schedule_create.add_argument(
        "--schedule-spec",
        default=None,
        help="JSON schedule specification (defaults to the live daily shape)",
    )
    p_schedule_create.add_argument("--timezone", default=None)
    for action, help_text in (
        ("schedule-pause", "Pause a scheduled task"),
        ("schedule-resume", "Resume a paused scheduled task"),
        ("schedule-delete", "Delete a scheduled task"),
    ):
        p_schedule_action = tasks_sub.add_parser(action, help=help_text)
        p_schedule_action.add_argument("schedule_id")

    p_research = sub.add_parser("research", help="Deep research")
    research_sub = p_research.add_subparsers(dest="research_command")
    p_research_send = research_sub.add_parser("send", help="Submit task")
    p_research_send.add_argument("--prompt", required=True)
    p_research_check = research_sub.add_parser("check", help="Check progress")
    p_research_check.add_argument("chat_id")
    p_research_get = research_sub.add_parser("get", help="Get result")
    p_research_get.add_argument("chat_id")
    p_research_get.add_argument("--output", default=None)
    p_research_get.add_argument(
        "--format",
        choices=("md", "json"),
        default=None,
        help="Output format (md default, json)",
    )
    p_research_export = research_sub.add_parser(
        "export-notebook", help="Export a finished report to a Notebook"
    )
    p_research_export.add_argument("chat_id")
    p_research_export.add_argument("notebook")

    p_list = sub.add_parser("list", help="List chats")
    list_group = p_list.add_mutually_exclusive_group()
    list_group.add_argument(
        "--limit",
        type=_non_negative_int,
        default=None,
        help="Load older pages until this many chats are available",
    )
    list_group.add_argument(
        "--all",
        action="store_true",
        help="Load every page of chat history (like scrolling the sidebar to the bottom)",
    )
    p_list.add_argument(
        "--refresh",
        action="store_true",
        help="Reload the newest page from Gemini instead of using the startup cache",
    )
    p_list.add_argument(
        "--notebook",
        default=None,
        help="List only chats inside this Notebook",
    )

    p_notebooks = sub.add_parser("notebooks", help="Manage Notebooks")
    notebooks_sub = p_notebooks.add_subparsers(dest="notebooks_command")
    notebooks_sub.add_parser("list", help="List Notebooks")
    p_nb_get = notebooks_sub.add_parser("get", help="Show one Notebook")
    p_nb_get.add_argument("notebook")
    p_nb_create = notebooks_sub.add_parser("create", help="Create a Notebook")
    p_nb_create.add_argument("title")
    p_nb_create.add_argument(
        "--type",
        choices=("organize", "study"),
        default="organize",
        help="Notebook mode (default: organize)",
    )
    p_nb_update = notebooks_sub.add_parser("update", help="Update Notebook settings")
    p_nb_update.add_argument("notebook")
    p_nb_update.add_argument("--title", default=None)
    p_nb_update.add_argument("--instructions", default=None)
    p_nb_update.add_argument("--memory", choices=("on", "off"), default=None)
    p_nb_update.add_argument("--emoji", default=None)
    p_nb_delete = notebooks_sub.add_parser("delete", help="Delete a Notebook")
    p_nb_delete.add_argument("notebook")
    p_nb_chats = notebooks_sub.add_parser("chats", help="List chats in a Notebook")
    p_nb_chats.add_argument("notebook")
    nb_chats_group = p_nb_chats.add_mutually_exclusive_group()
    nb_chats_group.add_argument("--limit", type=_non_negative_int, default=None)
    nb_chats_group.add_argument("--all", action="store_true")
    p_nb_chats.add_argument("--refresh", action="store_true")
    p_nb_attach = notebooks_sub.add_parser("attach", help="Move an existing chat into a Notebook")
    p_nb_attach.add_argument("chat_id")
    p_nb_attach.add_argument("notebook")
    p_nb_detach = notebooks_sub.add_parser("detach", help="Remove a chat from its Notebook")
    p_nb_detach.add_argument("chat_id")

    p_read = sub.add_parser("read", help="Read chat")
    p_read.add_argument("chat_id")
    p_read.add_argument("--max-turns", type=int, default=30)
    p_read.add_argument("--output", default=None)

    sub.add_parser("models", help="List the models available to this account")

    p_download = sub.add_parser("download", help="Download image")
    p_download.add_argument("url", help="Image URL")
    p_download.add_argument("--output", "-o", default=None)

    sub.add_parser("inspect", help="Account probe")
    return parser


async def run(args: argparse.Namespace) -> int:
    commands = {
        "ask": cmd_ask,
        "download": cmd_download,
        "edit": cmd_edit,
        "image-edit": cmd_image_edit,
        "inspect": cmd_inspect,
        "list": cmd_list,
        "models": cmd_models,
        "notebooks": cmd_notebooks,
        "quota": cmd_quota,
        "read": cmd_read,
        "reply": cmd_reply,
    }
    if command := commands.get(args.command):
        return await command(args)
    if args.command == "research":
        research_commands = {
            "send": cmd_research_send,
            "check": cmd_research_check,
            "get": cmd_research_get,
            "export-notebook": cmd_research_export_notebook,
        }
        research_command = getattr(args, "research_command", None)
        if isinstance(research_command, str) and (
            command := research_commands.get(research_command)
        ):
            return await command(args)
        raise SystemExit("Usage: research {send|check|get|export-notebook}")
    if args.command == "tasks":
        tasks_commands = {
            "list": cmd_tasks_list,
            "search": cmd_tasks_search,
            "goal": cmd_tasks_goal,
            "schedules": cmd_tasks_schedules,
            "schedule-read": cmd_tasks_schedule_read,
            "schedule-create": cmd_tasks_schedule_create,
            "schedule-pause": cmd_tasks_schedule_pause,
            "schedule-resume": cmd_tasks_schedule_resume,
            "schedule-delete": cmd_tasks_schedule_delete,
        }
        tasks_command = getattr(args, "tasks_command", None)
        if isinstance(tasks_command, str) and (command := tasks_commands.get(tasks_command)):
            return await command(args)
        raise SystemExit(
            "Usage: tasks {list|search|goal|schedules|schedule-read|"
            "schedule-create|schedule-pause|schedule-resume|schedule-delete}"
        )
    raise SystemExit(
        "Usage: gemini-webapi {ask|reply|edit|image-edit|research|list|read|"
        "models|download|inspect|quota|tasks|notebooks}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
