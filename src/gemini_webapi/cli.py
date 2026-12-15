"""Command-line interface for gemini-webapi."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .client import GeminiClient
from .constants import COOKIE_1PSID, COOKIE_1PSIDTS, AccountStatus
from .exceptions import AuthError
from .types import GeneratedImage, Image, ModelOutput, WebImage
from .utils import (
    load_cookies_file,
    load_netscape_cookies_file,
    save_cookies_file,
    save_netscape_cookies_file,
)
from .utils.logger import logger, set_log_level

_DOWNLOAD_HOST_SUFFIXES = ("google.com", "googleusercontent.com", "googleapis.com", "gstatic.com")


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
        output = await _run_generation(
            args,
            lambda: client.generate_content(args.prompt, files=files, model=args.model),
            lambda: client.generate_content_stream(args.prompt, files=files, model=args.model),
        )
        _print_images(output)
        _print_chat_id(output)
        return 0
    finally:
        await _cleanup(client, args, file_cookies)


async def cmd_reply(args: argparse.Namespace) -> int:
    client, file_cookies = await _init_client(args)
    try:
        latest = await client.fetch_latest_chat_response(args.chat_id)
        chat_kwargs: dict[str, object] = {"cid": args.chat_id, "model": args.model}
        if latest:
            chat_kwargs["metadata"] = list(latest.metadata)
            chat_kwargs["rcid"] = latest.rcid
        chat = client.start_chat(**chat_kwargs)

        output = await _run_generation(
            args,
            lambda: chat.send_message(args.prompt),
            lambda: chat.send_message_stream(args.prompt),
        )
        _print_images(output)
        print(f"\n---\nChat ID: {args.chat_id}")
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
        document = await client.fetch_deep_research_document(cid)
        if document is not None:
            text = document.markdown
        else:
            latest = await client.fetch_latest_chat_response(cid)
            if latest is None:
                raise SystemExit(f"No response for chat {cid}. Research may still run.")
            text = latest.text or ""
        _write_or_print(text, getattr(args, "output", None), "Saved research result")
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
        items = client.list_chats()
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

    p_reply = sub.add_parser("reply", help="Continue chat")
    p_reply.add_argument("chat_id", help="Chat ID (c_...)")
    p_reply.add_argument("prompt", help="Prompt text")
    p_reply.add_argument("--no-stream", action="store_true")

    p_research = sub.add_parser("research", help="Deep research")
    research_sub = p_research.add_subparsers(dest="research_command")
    p_research_send = research_sub.add_parser("send", help="Submit task")
    p_research_send.add_argument("--prompt", required=True)
    p_research_check = research_sub.add_parser("check", help="Check progress")
    p_research_check.add_argument("chat_id")
    p_research_get = research_sub.add_parser("get", help="Get result")
    p_research_get.add_argument("chat_id")
    p_research_get.add_argument("--output", default=None)

    sub.add_parser("list", help="List chats")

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
        "inspect": cmd_inspect,
        "list": cmd_list,
        "models": cmd_models,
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
        }
        research_command = getattr(args, "research_command", None)
        if isinstance(research_command, str) and (
            command := research_commands.get(research_command)
        ):
            return await command(args)
        raise SystemExit("Usage: research {send|check|get}")
    raise SystemExit("Usage: gemini-webapi {ask|reply|research|list|read|models|download|inspect}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
