<!-- markdownlint-disable MD033 MD041 -->

<p align="center">
    <img src="https://raw.githubusercontent.com/HanaokaYuzu/Gemini-API/master/assets/banner.png" width="55%" alt="Gemini Banner" align="center">
</p>
<p align="center">
    <a href="https://pypi.org/project/gemini-webapi">
        <img src="https://img.shields.io/pypi/v/gemini-webapi" alt="PyPI"></a>
    <a href="https://pepy.tech/project/gemini-webapi">
        <img src="https://static.pepy.tech/badge/gemini-webapi" alt="Downloads"></a>
    <a href="https://github.com/HanaokaYuzu/Gemini-API/network/dependencies">
        <img src="https://img.shields.io/librariesio/github/HanaokaYuzu/Gemini-API" alt="Dependencies"></a>
    <a href="https://github.com/HanaokaYuzu/Gemini-API/blob/master/LICENSE">
        <img src="https://img.shields.io/github/license/HanaokaYuzu/Gemini-API" alt="License"></a>
    <a href="https://github.com/psf/black">
        <img src="https://img.shields.io/badge/code%20style-black-000000.svg" alt="Code style"></a>
</p>
<p align="center">
    <a href="https://star-history.com/#HanaokaYuzu/Gemini-API">
        <img src="https://img.shields.io/github/stars/HanaokaYuzu/Gemini-API?style=social" alt="GitHub stars"></a>
    <a href="https://github.com/HanaokaYuzu/Gemini-API/issues">
        <img src="https://img.shields.io/github/issues/HanaokaYuzu/Gemini-API?style=social&logo=github" alt="GitHub issues"></a>
    <a href="https://github.com/HanaokaYuzu/Gemini-API/actions/workflows/pypi-publish.yml">
        <img src="https://github.com/HanaokaYuzu/Gemini-API/actions/workflows/pypi-publish.yml/badge.svg" alt="CI"></a>
</p>

# <img src="https://raw.githubusercontent.com/HanaokaYuzu/Gemini-API/master/assets/logo.svg" width="35px" alt="Gemini Icon" /> Gemini-API

A reverse-engineered asynchronous Python wrapper for the [Google Gemini](https://gemini.google.com) web app (formerly Bard).

## Features

- **Persistent Cookies** - Automatically refreshes cookies in background. Optimized for always-on services.
- **Image Generation** - Natively supports generating, editing, and saving full-size images with natural language.
- **Video & Audio Generation** - Supports generating videos and audio/music content natively.
- **Live Media Tools** - Single-select image, video, music, Canvas, Google Search, Deep Research, and Guided Learning tools with live option controls and Canvas artifacts.
- **Deep Research** - Full deep research workflow with plan creation, status polling, and result retrieval.
- **Skills** - Supports managing Gemini's live managed Skills (the replacement for Gems) and mentioning them in chat turns.
- **Notebooks** - Create/manage Gemini Notebooks, start chats inside a Notebook, attach existing chats, and continue Notebook chats with instructions/memory applied.
- **Temporary Chats** - Temporary chats and per-turn temporary mode are not saved in Gemini history.
- **Prompt Editing** - Edit earlier user prompts and regenerate from the selected turn.
- **Tasks & Schedules** - Tasks mode with live progress events, goals, search, and scheduled Tasks.
- **Extension Support** - Supports generating content with [Gemini extensions](https://gemini.google.com/extensions), such as YouTube and Gmail.
- **Classified Outputs** - Categorizes text, thoughts, images, videos, and audio in the response.
- **Streaming Mode** - Supports stream generation, yielding partial outputs as they are generated.
- **CLI Tool** - Standalone command-line interface for quick interactions.
- **Official Flavor** - Provides a simple and elegant interface inspired by [Google Generative AI](https://ai.google.dev/tutorials/python_quickstart)'s official API.
- **Asynchronous** - Utilizes `asyncio` to run generation tasks and return outputs efficiently.

## Table of Contents

- [Features](#features)
- [Table of Contents](#table-of-contents)
- [Installation](#installation)
- [Authentication](#authentication)
- [Usage](#usage)
  - [Initialization](#initialization)
  - [Generate Content](#generate-content)
  - [Live Tools and Media Options](#live-tools-and-media-options)
  - [Generate Content with Files](#generate-content-with-files)
  - [Conversations Across Multiple Turns](#conversations-across-multiple-turns)
  - [Continue Previous Conversations](#continue-previous-conversations)
  - [Notebooks](#notebooks)
  - [Edit a Previous Prompt](#edit-a-previous-prompt)
  - [Read Conversation History](#read-conversation-history)
  - [Delete Previous Conversations from Gemini History](#delete-previous-conversations-from-gemini-history)
  - [Temporary Mode](#temporary-mode)
  - [Streaming Mode](#streaming-mode)
  - [Select Language Model](#select-language-model)
  - [List Available Models](#list-available-models)
  - [Check Usage Limits](#check-usage-limits)
  - [Usage Limit Errors and Recovery Windows](#usage-limit-errors-and-recovery-windows)
  - [Manage Managed Skills (replaces deprecated Gems)](#manage-managed-skills-replaces-deprecated-gems)
  - [Retrieve Model's Thought Process](#retrieve-models-thought-process)
  - [Retrieve Images in Response](#retrieve-images-in-response)
  - [Generate and Edit Images](#generate-and-edit-images)
  - [Retrieve Videos and Audio](#retrieve-videos-and-audio)
  - [Generate Content with Gemini Extensions](#generate-content-with-gemini-extensions)
  - [Check and Switch to Other Reply Candidates](#check-and-switch-to-other-reply-candidates)
  - [Deep Research](#deep-research)
  - [Tasks Mode](#tasks-mode)
  - [Logging Configuration](#logging-configuration)
- [CLI Tool](#cli-tool)
  - [Cookie Setup](#cookie-setup)
  - [CLI Commands](#cli-commands)
  - [Deep Research Workflow](#deep-research-workflow)
- [References](#references)
- [Stargazers](#stargazers)

## Installation

> [!NOTE]
>
> This package requires Python 3.11 or higher.

<!-- Split line -->

> [!IMPORTANT]
>
> Chat generation now uses Gemini's WebChannel `processSession` transport and its
> BotGuard attestation. The attestation runs in a small Node.js sidecar, so you also
> need Node.js and `playwright-core` (`npm install playwright-core`) plus a Chrome or
> Chromium installation. If it is not on Node's default resolution path, point
> `GEMINI_BOTGUARD_NODE_PATH` at the directory containing `playwright-core`
> (usually the project's `node_modules` directory; a parent directory containing
> `node_modules` is also accepted), and set `GEMINI_BOTGUARD_CHROME` when Chrome
> is not in a standard location.
>
> Each `GeminiClient` starts its own sidecar and browser context using that client's
> cookies, so different accounts are isolated. The WAA API key, request key and
> challenge are read from the live Gemini page traffic rather than hardcoded. Locale,
> timezone, proxy, and the browser User-Agent are passed from the client to the
> sidecar directly: locale/timezone follow the client (`language`/`timezone`), and the
> User-Agent (plus Playwright's derived platform metadata) always mirrors the exact
> default User-Agent sent by `curl_cffi` for the configured `impersonate` profile
> instead of the container OS. Browser identity is not read from separate environment
> overrides, so the sidecar and HTTP client stay in sync.
>
> In Docker, install Chrome/Chromium with its shared libraries and run with enough
> `/dev/shm` (the sidecar already passes `--no-sandbox` and
> `--disable-dev-shm-usage`). Headless Chrome is used by default and falls back to
> headful when a display is available. If BotGuard rejects pure headless mode, run
> under Xvfb and force headful mode:
>
> ```bash
> xvfb-run -a env GEMINI_BOTGUARD_HEADLESS=false python your_app.py
> ```
>
> `GEMINI_BOTGUARD_HEADLESS` accepts `auto` (default), `true` or `false`.

Install or update the package with pip.

```sh
pip install -U gemini_webapi
```

Optionally, the package offers a way to automatically import cookies from your local browser via optional dependency `browser-cookie3`. To enable this feature, install `gemini_webapi[browser]` instead. Firefox and LibreWolf are preferred for renewable sessions; supported browsers are listed in the [browser-cookie3](https://github.com/borisbabic/browser_cookie3) repository.

```sh
pip install -U gemini_webapi[browser]
```

## Authentication

> [!TIP]
>
> If `browser-cookie3` is installed, you can skip this step and go directly to the [usage](#usage) section. Just make sure you are logged in to <https://gemini.google.com> in your browser.

- Go to <https://gemini.google.com> and log in with your Google account
- Press F12 to open the web inspector, go to the `Network` tab, and refresh the page
- Click any request and copy the cookie values of `__Secure-1PSID` and `__Secure-1PSIDTS`

> [!NOTE]
>
> If your application is deployed in a containerized environment (e.g. Docker), you may want to persist the cookies with a volume to avoid re-authentication every time the container rebuilds. You can set `GEMINI_COOKIE_PATH` environment variable to specify the path where auto-refreshed cookies are stored. Make sure the path is writable by the application.
>
> Here's part of a sample `docker-compose.yml` file:

```yaml
services:
  main:
    environment:
      GEMINI_COOKIE_PATH: /tmp/gemini_webapi
    volumes:
      - ./gemini_cookies:/tmp/gemini_webapi
```

> [!NOTE]
>
> The API's auto-cookie-refreshing feature doesn't require `browser-cookie3` and is enabled by default. It allows you to keep the API service running without worrying about cookie expiration.
>
> This feature may require you to log in to your Google account again in the browser. This is expected behavior and won't affect the API's functionality.
>
> To avoid this, it's recommended to get cookies from a separate browser session and close it as soon as possible for best utilization (e.g. a fresh login in the browser's private mode). More details can be found [in issue #6](https://github.com/HanaokaYuzu/Gemini-API/issues/6).

<!-- markdownlint-disable-line MD028 -->

> [!TIP]
>
> If cookies expire frequently, use Firefox (or LibreWolf) to extract cookies. Recent versions of Chromium-based browsers use "Device Bound Session Credentials" (DBSC), which binds cookies to the Chrome profile and prevents them from being renewed through the HTTP rotation endpoint.
>
> Firefox-sourced cookies work with the new `processSession` transport and BotGuard sidecar: browser import preserves the full Google cookie set (including `SAPISID`/`__Secure-1PAPISID` needed for request signing), background rotation continues through `RotateCookies`, and volatile rotated cookies (`__Secure-1PSIDTS`, `*PSIDCC`) are refreshed in place inside the existing BotGuard sidecar without restarting the browser context. The sidecar is rebuilt only when the stable signed-in identity changes or the browser rejects a cookie update.

## Usage

### Initialization

Import the required packages and initialize a client with your cookies from the previous step. After successful initialization, the API will automatically refresh `__Secure-1PSIDTS` in the background as long as the process is alive.

```python
import asyncio
from gemini_webapi import GeminiClient

# Replace with the Cookie request header of a signed-in gemini.google.com session.
# It must include __Secure-1PSID; the rest of the signed-in set is now required too.
Cookie_Header = "__Secure-1PSID=...; __Secure-1PSIDTS=...; SID=...; HSID=...; SSID=...; APISID=...; SAPISID=...; OSID=..."


async def main():
    # If browser-cookie3 is installed, simply use `client = GeminiClient()`
    client = GeminiClient(cookies=Cookie_Header, proxy=None)
    await client.init(timeout=30, auto_close=False, close_delay=300, auto_refresh=True)


asyncio.run(main())
```

> [!TIP]
>
> `auto_close` and `close_delay` are optional arguments for automatically closing the client after a certain period of inactivity. This feature is disabled by default. In an always-on service like a chatbot, it's recommended to set `auto_close` to `True` with a reasonable `close_delay` value for better resource management.

### Generate Content

Ask a single-turn question by calling `GeminiClient.generate_content`, which returns a `gemini_webapi.ModelOutput` object containing the generated text, images, thoughts, and conversation metadata.

```python
async def main():
    response = await client.generate_content("Hello World!")
    print(response.text)


asyncio.run(main())
```

> [!TIP]
>
> Simply use `print(response)` to get the same output if you just want to see the response text.

### Live Tools and Media Options

Pass `tool` to `generate_content`, `generate_content_stream`, `ChatSession.send_message`, or `ChatSession.send_message_stream`. Tool selection is **single-select**: selecting more than one tool raises an error. Each option group is single-select too, so passing more than one value for an option raises an error.

Available tools: `"image"`, `"video"`, `"music"`, `"canvas"`, `"search"`, `"deep_research"`, and `"guided_learning"`. Deep Research uses the unified `tool="deep_research"` mode; `client.deep_research()` and its plan/start helpers run that mode automatically. Guided Learning is the web UI's Guided Learning / Study mode (menu labels vary by UI language).

| Tool              | Options         | Live values (default first)                                                                                                                                                                                                                                                                                        |
| ----------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `image`           | `image_options` | `aspect_ratio`: `"1:1"`, `"9:16"`, `"3:4"`, `"4:3"`, `"16:9"`; `format`: `"image"`, `"gif"`; `resolution`: `"1K"`, `"2K"` (when exposed for the account)                                                                                                                                                           |
| `video`           | `video_options` | `aspect_ratio`: `"16:9"`, `"9:16"`; `format`: `"video"`, `"gif"`                                                                                                                                                                                                                                                   |
| `music`           | `music_options` | `duration`: `"short"`, `"standard"`; `vocals`: `"custom"`, `"lyrics"`, `"instrumental"`; `genre`: `"pop"`, `"hip_hop"`, `"rock"`, `"kpop"`, `"latin"`, `"electronic"`, `"rnb"`, `"country"`, `"afrobeat"`, `"reggae"`, `"jazz_blues"`, `"classical"`, `"folk"`, `"lofi"`, `"acoustic"`, `"cinematic"`, `"ambient"` |
| `canvas`          | none            | no options                                                                                                                                                                                                                                                                                                         |
| `search`          | none            | no options                                                                                                                                                                                                                                                                                                         |
| `deep_research`   | none            | use `client.deep_research()` for the full workflow, or `tool="deep_research"` for the first planning turn                                                                                                                                                                                                          |
| `guided_learning` | none            | no options                                                                                                                                                                                                                                                                                                         |

Omitting an option lets the live web defaults apply: image sends no option fields, video uses landscape `16:9` + normal video format, and music sends no option fields. Options can be passed as dictionaries or the exported `ImageOptions`, `VideoOptions`, and `MusicOptions` models.

Available tools, options and models depend on the account's tier and are resolved dynamically from the live web configuration rather than hardcoded. `GetUserStatus` provides the companion option groups, capability flags and selectable model list; the client applies the web UI's required-flag checks and stores the resolved groups on `client.media_option_groups` (`MediaOptionGroup`/`MediaOption` models with localized titles and feature IDs) and the usable tools on `client.available_media_tools`. Free and paid tiers can therefore expose different capabilities: for example, a free account may not offer video creation, may expose fewer image controls, and may only allow its discovered model(s) without the broader model choice available on paid tiers. Omitting a tool option always keeps the live default; passing an explicit option/tool/model that the current account does not expose raises an error before the upload or generation request is sent, matching the web UI where unavailable controls are hidden.

Replies across regular and Guided Learning chats can include follow-up suggestion cards or elicitation choices from the web UI. These are exposed on `response.follow_ups` as `FollowUpSuggestion` objects (`label`, `query`, `query_intent`, `kind`, `group_message`), and their markup is removed from `response.text`. Pass a suggestion back with `follow_up=` on `generate_content`, `generate_content_stream`, `ChatSession.send_message`, or `ChatSession.send_message_stream` to continue the conversation as if the card was clicked in the web UI. Elicitation groups use `kind="elicitation"`; `group_message` is only the prompt shown above the choices.

```python
from gemini_webapi.types import MusicDuration, MusicGenre, MusicVocals


async def main():
    # Image with live aspect ratio and GIF output
    image = await client.generate_content(
        "A tiny red heart beating on a white background",
        tool="image",
        image_options={"aspect_ratio": "16:9", "format": "gif"},
    )
    print(image.images)  # GeneratedGif for GIF output

    # Video with portrait aspect ratio and GIF output
    video = await client.generate_content(
        "A tiny red balloon floating up into a blue sky",
        tool="video",
        video_options={"aspect_ratio": "9:16", "format": "gif"},
    )

    # Music with live duration/vocals/genre options
    music = await client.generate_content(
        "A soft rainy lofi beat",
        tool="music",
        music_options={
            "duration": MusicDuration.SHORT,
            "vocals": MusicVocals.INSTRUMENTAL,
            "genre": MusicGenre.LOFI,
        },
    )
    print(music.media)

    # Canvas returns file artifacts in ModelOutput.canvas_artifacts
    canvas = await client.generate_content(
        "Create a tiny webpage that says Hello Canvas.",
        tool="canvas",
    )
    for artifact in canvas.canvas_artifacts:
        print(artifact.filename, artifact.title, artifact.url)

    # Google Search tool
    search = await client.generate_content(
        "What is the current UTC time?",
        tool="search",
    )
    print(search.text)

    # Guided Learning returns a "Study" mode reply; regular replies may also
    # include follow-up suggestions exposed on response.follow_ups
    study = await client.generate_content(
        "Explain the Pythagorean theorem step by step.",
        tool="guided_learning",
    )
    print(study.text)
    if study.follow_ups:
        suggestion = study.follow_ups[0]
        print(suggestion.label, suggestion.query_intent)
        quiz = await client.generate_content(
            suggestion.query,
            tool="guided_learning",
            follow_up=suggestion,
        )
        print(quiz.text)


asyncio.run(main())
```

### Generate Content with Files

Gemini supports file input, including images and documents. Optionally, you can pass files as a list of paths in `str` or `pathlib.Path` to `GeminiClient.generate_content` together with a text prompt.

```python
async def main():
    response = await client.generate_content(
        "Introduce the contents of these two files. Is there any connection between them?",
        files=["assets/sample.pdf", Path("assets/banner.png")],
    )
    print(response.text)


asyncio.run(main())
```

### Conversations Across Multiple Turns

If you want to keep the conversation continuous, use `GeminiClient.start_chat` to create a `gemini_webapi.ChatSession` object and send messages through it. The conversation history will be handled automatically and updated after each turn.

```python
async def main():
    chat = client.start_chat()
    response1 = await chat.send_message(
        "Introduce the contents of these two files. Is there any connection between them?",
        files=["assets/sample.pdf", Path("assets/banner.png")],
    )
    print(response1.text)
    response2 = await chat.send_message(
        "Use image generation tool to modify the banner with another font and design."
    )
    print(response2.text, response2.images, sep="\n\n----------------------------------\n\n")


asyncio.run(main())
```

> [!TIP]
>
> Same as `GeminiClient.generate_content`, `ChatSession.send_message` also accepts `image` as an optional argument.

### Edit a Previous Prompt

Use `ChatSession.edit_prompt` (or `edit_prompt_stream` for streaming output) to replace an earlier user prompt and regenerate from it, matching the live web UI's edit action. Editing an earlier prompt truncates the later turns, as the web app does.

`turn_index` selects the user prompt chronologically among the fetched history (`0` = oldest). The client resolves the preceding model turn's `rid`/`rcid` and sends them as the live edit parent ids. Leave `turn_index` as `None` for the live first-turn edit shape (empty parent ids), or pass `rid`/`rcid` explicitly. Increase `history_limit` when editing older prompts in long conversations.

```python
async def main():
    chat = client.start_chat(cid="c_abc123")

    # Replace the second user prompt (0-based among fetched user prompts)
    edited = await chat.edit_prompt(
        "Reply with one word: gamma",
        turn_index=1,
    )
    print(edited.text)

    # Streaming variant
    async for chunk in chat.edit_prompt_stream(
        "Reply with one word: delta",
        turn_index=1,
    ):
        print(chunk.text_delta, end="", flush=True)


asyncio.run(main())
```

### Continue Previous Conversations

To manually retrieve previous conversations, you can pass a previous `ChatSession`'s metadata to `GeminiClient.start_chat` when creating a new `ChatSession`. Alternatively, you can persist previous metadata to a file or database if you need to access it after the current Python process has exited.

```python
async def main():
    # Start a new chat session
    chat = client.start_chat()
    response = await chat.send_message("Fine weather today")

    # Save chat's metadata
    previous_session = chat.metadata

    # Load the previous conversation
    previous_chat = client.start_chat(metadata=previous_session)
    response = await previous_chat.send_message("What was my previous message?")
    print(response)


asyncio.run(main())
```

### Notebooks

Gemini Notebooks group chats, custom instructions, memory and sources. You can create a Notebook, run chats inside it, attach an existing chat, and continue Notebook chats so the Notebook context is applied automatically.

```python
from gemini_webapi.types import NotebookType


async def main():
    # Create a Notebook (ORGANIZE = 1, STUDY = 3)
    notebook = await client.create_notebook(
        "Project Research",
        type=NotebookType.ORGANIZE,
    )

    # Update custom instructions / memory (unspecified fields are preserved)
    notebook = await client.update_notebook(
        notebook,
        instructions="Always answer concisely in English.",
        memory_enabled=True,
    )

    # Start a new chat inside the Notebook
    chat = client.start_chat(notebook=notebook)
    response = await chat.send_message("Summarize this project")
    print(response.text)

    # Continue or inspect Notebook membership
    history = await client.read_chat(chat.cid)
    print(history.notebook)

    # Resume from metadata/cid only: the Notebook is auto-detected on first send
    resumed = client.start_chat(metadata=chat.metadata)
    await resumed.send_message("What did I ask first?")

    # Attach an existing normal chat, move it back out again
    await client.attach_chat_to_notebook("c_abc123", notebook)
    await client.remove_chat_from_notebook("c_abc123")

    # List Notebooks / chats inside a Notebook
    notebooks = await client.list_notebooks()
    notebook_chats = await client.list_chats(refresh=True, notebook=notebook)

    # Delete the Notebook (also deletes its chats and sources everywhere)
    await client.delete_notebook(notebook)


asyncio.run(main())
```

Notebook arguments accept a `Notebook` object, UUID, `notebooks/<uuid>` resource name, or the Gemini Notebook URL. `ChatInfo` (from `list_chats`) and `ChatHistory` (from `read_chat`) expose a `.notebook` field with the Notebook UUID. Temporary chats cannot be used inside a Notebook. Uploading Notebook sources is not included yet.

### Read Conversation History

You can read the conversation history of a specific chat by calling `GeminiClient.read_chat` with the chat ID. It returns a `ChatHistory` object containing a list of `ChatTurn` objects ordered from newest to oldest.

```python
async def main():
    chat = client.start_chat()
    await chat.send_message("What is the capital of France?")

    # Read the chat history
    history = await client.read_chat(chat.cid)
    if history:
        for turn in history.turns:
            print(f"[{turn.role.upper()}] {turn.text}")
            print("\n----------------------------------\n")


asyncio.run(main())
```

To list chats, use `GeminiClient.list_chats`. Like the live web sidebar, `list_chats()`
returns only the pages already loaded (the initial page after init, plus pages fetched by
`fetch_more_chats`, which loads 20 older chats per call). Successful non-temporary
generations also update the cached list locally like the live web (new conversations are
added with the streamed `TITLE_GENERATION` title when available, falling back to a
prompt-based placeholder; existing ones bump their timestamp). Pass
`limit` to lazily load until enough chats are cached, or call `fetch_all_chats` to
explicitly load the entire history:

```python
async def main():
    # Currently loaded page(s), matching the live sidebar before scrolling
    chats = await client.list_chats()
    if chats:
        for chat_info in chats:
            print(f"{chat_info.cid}: {chat_info.title}")

    # Next page of 20 older chats, like scrolling to the bottom
    older = await client.fetch_more_chats()

    # Load older pages until at least 50 chats are cached (optionally refresh first)
    newest = await client.list_chats(limit=50, refresh=True)

    # Explicitly scroll to the end and load every older page
    all_chats = await client.fetch_all_chats()


asyncio.run(main())
```

### Delete Previous Conversations from Gemini History

You can delete a specific chat from Gemini history on the server by calling `GeminiClient.delete_chat` with the chat ID.

```python
async def main():
    # Start a new chat session
    chat = client.start_chat()
    await chat.send_message("This is a temporary conversation.")

    # Delete the chat
    await client.delete_chat(chat.cid)
    print(f"Chat deleted: {chat.cid}")


asyncio.run(main())
```

### Temporary Mode

You can start a temporary chat by passing `temporary=True` to `GeminiClient.generate_content`, `generate_content_stream`, `ChatSession.send_message`, or `ChatSession.send_message_stream`. Temporary chats won't be saved in Gemini history; switching temporary mode within a `ChatSession` clears the previous context and creates a new chat session under the hood. The CLI exposes the same behavior with `--temporary` on `ask`, `reply`, and `edit`.

```python
async def main():
    response = await client.generate_content("Hello World!", temporary=True)
    print(response.text, "\n\n----------------------------------\n\n")

    chat = client.start_chat()
    await chat.send_message("Fine weather today", temporary=False)
    response2 = await chat.send_message("What's my last message?", temporary=True)
    print(response2.text)


asyncio.run(main())
```

### Streaming Mode

For longer responses, you can use streaming mode to receive partial outputs as they are generated. This provides a more responsive user experience, especially for real-time applications like chatbots.

The `generate_content_stream` method yields `ModelOutput` objects where the `text_delta` attribute contains only the **new characters** received since the last yield, making it easy to display incremental updates.

```python
async def main():
    async for chunk in client.generate_content_stream(
        "What's the difference between 'await' and 'async for'?"
    ):
        print(chunk.text_delta, end="", flush=True)

    print()


asyncio.run(main())
```

> [!TIP]
>
> Streaming mode accepts the same arguments as `generate_content`. You can also use streaming mode in multi-turn conversations with `ChatSession.send_message_stream`.

### Select Language Model

You can specify which language model to use by passing the `model` argument to `GeminiClient.generate_content` or `GeminiClient.start_chat`. Omit it, or pass `None`, to let Google use your account's default model.

Models are discovered **dynamically** at init time from your account, along with the request headers and tier capacity each one needs. `list_models()` returns the models discovered for the current account; free and guest sessions may expose fewer entries, and only entries with `is_available=True` can be used. Pass a name, alias, display name or id string - or an `AvailableModel` straight from `list_models()`. Names follow whatever Google publishes to your account, so run the snippet below to see your own list rather than hardcoding one. Passing a model that is not available for the current account raises an error.

```python
async def main():
    for model in client.list_models() or []:
        print(model.model_name, "|", model.display_name, "| available:", model.is_available)

    model = next((m for m in client.list_models() or [] if m.is_available), None)
    response1 = await client.generate_content(
        "What's your language model version? Reply with the version number only.",
        model=model,
    )
    print(f"Model version ({model}): {response1.text}")

    chat = client.start_chat(model=model)
    response2 = await chat.send_message(
        "What's your language model version? Reply with the version number only."
    )
    print(f"Model version ({chat.model}): {response2.text}")


asyncio.run(main())
```

### List Available Models

The client dynamically discovers which models are available for your account at initialization. Use `GeminiClient.list_models` to see all available models and their details.

```python
async def main():
    await client.init()  # Make sure the client is initialized first
    models = client.list_models()
    if models:
        for model in models:
            print(f"{model.display_name}: {model.model_name}")


asyncio.run(main())
```

### Check Usage Limits

The current web app fetches usage limits from its `/usage` page via a GraphQL `executeQuery` request. Call `GeminiClient.fetch_usage_info()` to query the same endpoint and get the normalized pools (`current_5h`, `daily_cap`, `weekly`):

```python
async def main():
    usage = await client.fetch_usage_info()
    print(usage["subscription_tier"])
    for pool in usage["pools"]:
        print(pool["window"], pool["usage_percentage"], pool["remaining_credits"])
```

The result is cached in `client.usage_info` (or `None` until fetched).

### Usage Limit Errors and Recovery Windows

When the server rejects a generation because a quota is exhausted, the client raises `UsageLimitExceededError` with the server error message and parsed details:

- `error.code` - numeric BardErrorInfo code (for example `1030`, `1037`, `1056`) or live enum name.
- `error.reset_time` / `error.recovery_time` - recovery timestamp (aware UTC `datetime`) when the server or `/usage` pools provide one.
- The logged error includes the quota code and recovery time formatted in local time and UTC.

If the error itself has no reset timestamp, the client enriches it with the nearest `window_refreshes_at` from the cached `/usage` pools when available.

```python
from gemini_webapi import UsageLimitExceededError


async def main():
    try:
        output = await client.generate_content("Hello")
    except UsageLimitExceededError as exc:
        print(exc.code, exc.reset_time, exc.recovery_time)
        raise


asyncio.run(main())
```

`client.fetch_usage_info()` returns the normalized pools (`current_5h`, `daily_cap`, `weekly`) with `usage_percentage`, `remaining_credits`, and `window_refreshes_at`; `client.extra_quota` exposes the extra feature quota state and reset time. The CLI prints these with `gemini-webapi ... quota` and `inspect`.

### Manage Managed Skills (replaces deprecated Gems)

Gemini has deprecated Gems on the live web UI in favour of managed Skills. Use the Skills API below for new code:

```python
async def main():
    # Fetch the account's managed skills
    skills = await client.fetch_skills()

    # Create a skill (instructions are applied through UpdateManagedSkill)
    skill = await client.create_skill(
        name="python-tutor",
        description="Helpful Python programming tutor",
        instructions="You are an expert Python programming tutor.",
    )

    # Enable/disable or update it
    await client.set_skill_enabled(skill, False)
    await client.update_skill(skill, name="advanced-python-tutor", enabled=True)

    # Mention it in a chat turn, then delete it when no longer needed
    response = await client.generate_content(
        "Explain how list comprehensions work in Python",
        skills=skill,
    )
    print(response.text)
    await client.delete_skill(skill)
```

The live editor stores each skill as an uploaded `SKILL.md` archive; `create_skill` and `update_skill` upload that archive and register it through `SMuXte` (`cCSu7` list, `z11P6b` recommended, `fqaGEc` add recommended, `SMuXte` create/update/enable, `SL49ud` delete).

### Retrieve Model's Thought Process

When using models with thinking capabilities, the model's thought process will be populated in `ModelOutput.thoughts`.

Use `thinking_level="low" | "medium" | "high"` to choose how much reasoning the model spends. It defaults to `low`, the web UI's standard level.

```python
async def main():
    response = await client.generate_content(
        "What's 1+1?",
        thinking_level="medium",
    )
    print(response.thoughts)
    print(response.text)


asyncio.run(main())
```

### Retrieve Images in Response

Images in the API's output are stored as a list of `gemini_webapi.Image` objects. You can access the image title, URL, and description by calling `Image.title`, `Image.url` and `Image.alt` respectively.

```python
async def main():
    response = await client.generate_content("Send me some pictures of cats")
    for image in response.images:
        print(image, "\n\n----------------------------------\n\n")


asyncio.run(main())
```

### Generate and Edit Images

You can ask Gemini to generate and edit images with Nano Banana, Google's latest image model, using natural language.

> [!IMPORTANT]
>
> Google has some limitations on Gemini's image generation feature, so availability may vary by region/account. Here's a summary copied from [official documentation](https://support.google.com/gemini/answer/14286560) (as of Sep 10, 2025):
>
> > This feature's availability in any specific Gemini app is also limited to the supported languages and countries of that app.
> >
> > For now, this feature isn't available to users under 18.
> >
> > To use this feature, you must be signed in to Gemini Apps.

You can save images returned from Gemini locally by calling `Image.save()`. Optionally, you can specify the file path and file name by passing `path` and `filename` arguments to the function. This works for both `WebImage` and `GeneratedImage`.

```python
async def main():
    response = await client.generate_content(
        "Generate a picture of a cat",
        tool="image",
        image_options={"aspect_ratio": "1:1", "format": "image"},
    )
    for i, image in enumerate(response.images):
        await image.save(path="temp/", filename=f"cat_{i}.png", verbose=True)
        print(image, "\n\n----------------------------------\n\n")


asyncio.run(main())
```

`GeneratedImage.save(full_size=True)` is the default: it resolves the live full-size image through the same generated-image RPC the web UI uses and falls back to the larger URL suffix if needed. Pass `full_size=False` to save the preview URL instead.

You can also edit a previously generated image in its live conversation with `GeneratedImage.edit` or `GeminiClient.edit_image`. Images returned by `read_chat` retain the metadata needed for editing and full-size saving:

```python
from gemini_webapi import GeneratedImage


async def main():
    response = await client.generate_content(
        "Generate a picture of a cat wearing a scarf",
        tool="image",
    )
    image = next(image for image in response.images if isinstance(image, GeneratedImage))
    edited = await image.edit("Add a tiny red hat")
    # Equivalent: edited = await client.edit_image("Add a tiny red hat", image)
    for result in edited.images:
        await result.save(path="temp/", filename="cat_edited.png", verbose=True)


asyncio.run(main())
```

To create an animated GIF, pass `image_options={"format": "gif"}` (and optionally an `aspect_ratio`). GIF outputs are returned in `response.images` as `GeneratedGif` objects.

Image resolution selection (`1K` / `2K`) is a tier-dependent live web control, exposed only for accounts whose live configuration includes it. Pass `image_options={"resolution": "1K"}` or `"2K"` (or `ImageResolution.ONE_K` / `ImageResolution.TWO_K`) with `tool="image"` when available; omitting it keeps the browser's default resolution. If the current account does not expose resolution selection, passing it raises an error before sending a request. Use `client.media_option_groups` and `client.available_media_tools` to inspect the exact options available for the account.

> [!NOTE]
>
> By default, when asked to send images (like in the previous example), Gemini will send images fetched from the web instead of generating images with an AI model, unless you specifically ask it to "generate" images in your prompt. In this package, web images and generated images are treated differently as `WebImage` and `GeneratedImage`, and are automatically categorized in the output.

### Retrieve Videos and Audio

Gemini can generate videos and audio/music content. These are returned as `GeneratedVideo` and `GeneratedMedia` objects in `ModelOutput.videos` and `ModelOutput.media` respectively. You can save them to disk just like images.

> [!NOTE]
>
> Video and audio generation availability depends on your account tier and region.

```python
async def main():
    video_response = await client.generate_content(
        "A short video of a cat playing",
        tool="video",
        video_options={"aspect_ratio": "16:9", "format": "video"},
    )

    # Save generated videos
    for video in video_response.videos:
        result = await video.save(path="temp/", verbose=True)
        print(f"Video saved: {result}")

    music_response = await client.generate_content(
        "A calm acoustic guitar melody",
        tool="music",
        music_options={
            "duration": "short",
            "vocals": "instrumental",
            "genre": "acoustic",
        },
    )

    # Save generated media (audio/music)
    for media in music_response.media:
        result = await media.save(path="temp/", verbose=True)
        print(f"Media saved: {result}")


asyncio.run(main())
```

Use `video_options={"format": "gif"}` to receive a `GeneratedGif` in `response.images`; use `format="video"` for `GeneratedVideo` in `response.videos`.

> [!NOTE]
>
> `GeneratedMedia.save()` accepts a `download_type` parameter: `"audio"`, `"video"`, or `"both"` (default). Generated video/audio may take time to render — the save method will poll automatically until the content is ready.

### Generate Content with Gemini Extensions

> [!IMPORTANT]
>
> To access Gemini extensions in the API, you must activate them on the [Gemini website](https://gemini.google.com/extensions) first. As with image generation, Google also has limitations on the availability of Gemini extensions. Here's a summary copied from [official documentation](https://support.google.com/gemini/answer/13695044) (as of March 19, 2025):
>
> > To connect apps to Gemini, you must have​​​​ Gemini Apps Activity on.
> >
> > To use this feature, you must be signed in to Gemini Apps.
> >
> > Important: If you're under 18, Google Workspace and Maps apps currently only work with English prompts in Gemini.

After activating extensions for your account, you can access them in your prompts either in natural language or by starting your prompt with "@" followed by the extension keyword.

```python
async def main():
    response1 = await client.generate_content("@Gmail What's the latest message in my mailbox?")
    print(response1, "\n\n----------------------------------\n\n")

    response2 = await client.generate_content(
        "@Youtube What's the latest activity of Taylor Swift?"
    )
    print(response2, "\n\n----------------------------------\n\n")


asyncio.run(main())
```

> [!NOTE]
>
> For region availability, your Google account's **preferred language** only needs to be set to one of the three supported languages listed above. You can change your language settings [in your Google account settings](https://myaccount.google.com/language).

### Check and Switch to Other Reply Candidates

A response from Gemini sometimes contains multiple reply candidates with different generated content. You can check all candidates and choose one to continue the conversation. By default, the first candidate is chosen.

```python
async def main():
    # Start a conversation and list all reply candidates
    chat = client.start_chat()
    response = await chat.send_message("Recommend a science fiction book for me.")
    for candidate in response.candidates:
        print(candidate, "\n\n----------------------------------\n\n")

    if len(response.candidates) > 1:
        # Control the ongoing conversation flow by choosing candidate manually
        new_candidate = chat.choose_candidate(index=1)  # Choose the second candidate here
        followup_response = await chat.send_message(
            "Tell me more about it."
        )  # Will generate content based on the chosen candidate
        print(new_candidate, followup_response, sep="\n\n----------------------------------\n\n")
    else:
        print("Only one candidate available.")


asyncio.run(main())
```

### Deep Research

Gemini's deep research feature is an autonomous research agent that browses the web, analyzes sources, and produces a comprehensive report. You can access it programmatically through the API.

Under the hood this is an ordinary chat conversation: Gemini answers the first turn with a **plan**, and a second turn **confirms** it and starts the research. The task then runs server-side, detached from the session, so polling for the report does not require holding the conversation open.

The finished report is delivered as an **inline document**, not as reply text — the reply itself is only a short notice such as _"I've completed your research"_. `result.text` returns the report, and `result.document` exposes it with its id and title:

```python
result = await client.deep_research("...")
doc = result.document
print(doc.title)  # 'SQLite vs DuckDB for Analytics'
print(doc.content)  # markdown report: headings, tables, links, [cite: N] markers
print(doc.sources)  # the web sources those [cite: N] markers resolve to

doc.export("report.md")  # body + numbered source list
doc.export("report.json")  # structured id, title, content, sources
```

`export()` supports `md` and `json`. The format is inferred from the file suffix or
can be passed explicitly with `format=`. A path without a suffix gets the format's
extension. `result.export(...)` is a convenience wrapper around the finished document.

The same document is available on any deep research turn as `output.deep_research_document`, so a report can be recovered later from the chat alone:

```python
output = await client.fetch_latest_chat_response("c_abc123")
if (doc := output.deep_research_document) and doc.ready:
    print(doc.content)
```

A finished report can also be exported into a Notebook as a source, matching the web UI's **Share → Export to Notebook** action:

```python
url = await client.export_deep_research_to_notebook("c_abc123", notebook)
print(url)  # https://docs.google.com/document/d/...
```

The report is uploaded as a Google Doc and attached to the Notebook; `notebook` accepts a `Notebook` object, UUID, resource name, or Notebook URL.

> [!NOTE]
>
> Deep research availability depends on your account tier and region.

**Quick one-call method:**

```python
async def main():
    result = await client.deep_research(
        "Compare the top 3 cloud providers and their AI offerings",
    )
    print(f"Done: {result.done}")
    print(result.text)


asyncio.run(main())
```

Both turns run in a single chat session. Pass `model` to choose one, or `chat` to supply your own session and keep a reference to the conversation after the call returns.

> [!TIP]
>
> Reports commonly take 5-10 minutes, and longer for broad topics. Polling continues while Gemini still reports the research as running, even past `timeout`; the timeout only bounds retries after server activity can no longer be confirmed. It defaults to the client's `timeout` value (450 seconds), and polling defaults to 15 seconds per check to match the live web.

**Step-by-step workflow** for more control, including reviewing the plan before committing to it:

```python
async def main():
    # Plan and confirmation are two turns of one conversation, so share a chat session
    chat = client.start_chat()

    # Step 1: Create a research plan
    plan = await client.create_deep_research_plan(
        "What are the latest advancements in quantum computing?",
        chat=chat,
    )
    print(f"Title: {plan.title}")
    print(f"ETA: {plan.eta_text}")
    for step in plan.steps:
        print(f"  - {step}")

    # Step 2 (optional): Ask for changes on the same session to get a revised plan back
    # plan = await client.create_deep_research_plan("Focus on error correction", chat=chat)

    # Step 3: Confirm the plan to start the research
    await client.start_deep_research(plan, chat=chat)

    # Step 4: Poll for completion
    result = await client.wait_for_deep_research(
        plan,
    )

    print(result.text)


asyncio.run(main())
```

### Tasks Mode

Tasks mode is Gemini's live **Tasks** flow: Gemini plans a task, uses tools such as Google Search while working, streams progress updates, and returns the final answer with its plan/progress metadata.

Enable it with `task_mode=True` on `GeminiClient.generate_content`, `generate_content_stream`, `ChatSession.send_message`, or `ChatSession.send_message_stream`. Once a `ChatSession` has used Tasks mode, later turns default to it unless you pass `task_mode=False` for that turn.

```python
async def main():
    chat = client.start_chat()

    output = await chat.send_message(
        "Plan a one-day trip to Da Nang and summarize the weather.",
        task_mode=True,
    )
    print(output.text)

    progress = output.task_progress
    if progress:
        print(progress.title)
        print(progress.description)
        print(progress.steps)  # unique step titles in emission order
        print(progress.completed)
        for event in progress.events:
            print(event.completed, event.description, event.response_id)

    # Streaming exposes progress as frames arrive
    async for chunk in chat.send_message_stream("Summarize the benefits of green tea."):
        if chunk.task_progress:
            print("task:", chunk.task_progress.title, chunk.task_progress.steps)


asyncio.run(main())
```

`ModelOutput.task_progress` is a `TaskProgress` (or `None`). `TaskProgress.steps` lists unique step titles; `TaskProgress.events` contains `TaskProgressEvent` entries with `steps`, `summary`, `title`, `description`, `completed`, `response_id`, and `response_text`. Use `chat.refresh_task_progress()` or `await client.read_chat(cid)` to reload progress from a finished conversation.

Task goals and schedules are available through the same client:

```python
async def main():
    # Fetch a conversation's goal, list goals, or search them
    goal = await client.get_goal("c_abc123")
    if goal:
        print(goal.cid, goal.title, goal.status, goal.prompt)

    goals = await client.list_remy_goals()
    matches = await client.search_remy_goals("green tea")

    # Scheduled Tasks
    schedules = await client.list_remy_schedules()
    created = await client.create_remy_schedule(
        "Daily science brief",
        "Summarize today's top science news.",
        description="Morning science digest",
        schedule_spec=[[5]],
        timezone="Asia/Saigon",
    )
    if created:
        paused = await client.pause_remy_schedule(created)
        resumed = await client.resume_remy_schedule(paused or created)
        print(resumed)
        await client.delete_remy_schedule(created.id)


asyncio.run(main())
```

The full client surface includes `get_goal`, `list_goals`, `list_remy_goals`, `search_remy_goals`, `get_goal_details`, `mark_tasks_as_read`, `list_remy_schedules`, `get_remy_schedule`, `create_remy_schedule`, `update_remy_schedule`, `pause_remy_schedule`, `resume_remy_schedule`, and `delete_remy_schedule`; `ChatSession` also exposes `get_goal`, `mark_tasks_as_read`, and `refresh_task_progress`.

### Logging Configuration

This package uses [loguru](https://loguru.readthedocs.io/en/stable/) for logging and exposes a function `set_log_level` to control the log level. You can set the log level to one of the following values: `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`. The default value is `INFO`.

```python
from gemini_webapi import set_log_level

set_log_level("DEBUG")
```

> [!NOTE]
>
> Calling `set_log_level` for the first time will **globally** remove all existing loguru handlers. You may want to configure logging directly with loguru to avoid this issue and have more advanced control over logging behaviors.

## CLI Tool

The CLI is part of the `gemini_webapi` package and is installed as the `gemini-webapi` command. It can also be run with `python -m gemini_webapi.cli`. It supports single-turn questions, multi-turn chat, prompt editing, generated image editing, temporary chats, Tasks mode, goals/schedules, quota checks, deep research, image download, and account diagnostics.

### Cookie Setup

Export your cookies from [gemini.google.com](https://gemini.google.com) and save them as a JSON file. The CLI supports multiple formats:

```json
{ "__Secure-1PSID": "value...", "__Secure-1PSIDTS": "value..." }
```

You can also use a browser cookie extension export (array-of-objects format is supported). For Netscape `cookies.txt` exports, use `--cookies-netscape` instead of `--cookies-json`.

> [!NOTE]
>
> The CLI automatically persists updated cookies back to the JSON or Netscape cookie file after each run. Use `--no-persist` to disable this behavior.

### CLI Commands

**Global options** (placed before the subcommand):

```sh
--cookies-json PATH      Path to JSON cookie file (one of --cookies-json or --cookies-netscape is required)
--cookies-netscape PATH  Path to Netscape cookies.txt file
--proxy URL              Proxy URL
--account-index N      Google account index / X-Goog-AuthUser (default: 0)
--model NAME           Model name, alias or id (default: your account's default model)
--verbose              Enable debug logging
--no-persist           Don't update cookies file after run
--request-timeout SEC  HTTP timeout in seconds (default: 300)
--skip-verify          Skip SSL certificate verification
```

**Available commands:**

```sh
# Ask a single question (streams by default)
gemini-webapi --cookies-json cookies.json ask "What is quantum computing?"

# Ask using a Netscape cookies.txt export
gemini-webapi --cookies-netscape cookies.txt ask "What is quantum computing?"

# Ask with image input
gemini-webapi --cookies-json cookies.json ask --image photo.jpg "Describe this"

# Non-streaming mode
gemini-webapi --cookies-json cookies.json ask --no-stream "Hello"

# Temporary chat (not saved in Gemini history)
gemini-webapi --cookies-json cookies.json ask --temporary "Hello"

# Tasks mode with progress output
gemini-webapi --cookies-json cookies.json ask --task-mode "Plan a weekend trip to Hue"

# Continue a conversation (chat ID from previous output)
gemini-webapi --cookies-json cookies.json reply c_abc123 "Tell me more"
gemini-webapi --cookies-json cookies.json reply --task-mode c_abc123 "Continue the task"
gemini-webapi --cookies-json cookies.json reply --temporary c_abc123 "One-off follow-up"

# Edit a user prompt and regenerate (0 = oldest fetched user prompt)
gemini-webapi --cookies-json cookies.json edit c_abc123 "New prompt text" --turn-index 1
gemini-webapi --cookies-json cookies.json edit c_abc123 "New prompt text" --no-stream

# Edit the newest generated image in a chat
gemini-webapi --cookies-json cookies.json image-edit c_abc123 "Add a tiny red hat"

# List your chat history
gemini-webapi --cookies-json cookies.json list

# Read a specific chat conversation
gemini-webapi --cookies-json cookies.json read c_abc123

# List the models your account can use
gemini-webapi --cookies-json cookies.json models

# Download a generated image
gemini-webapi --cookies-json cookies.json download "https://..." -o output.png

# Usage pools, remaining credits, and reset windows
gemini-webapi --cookies-json cookies.json quota

# Tasks goals and scheduled Tasks
gemini-webapi --cookies-json cookies.json tasks list
gemini-webapi --cookies-json cookies.json tasks search "green tea"
gemini-webapi --cookies-json cookies.json tasks goal c_abc123
gemini-webapi --cookies-json cookies.json tasks schedules
gemini-webapi --cookies-json cookies.json tasks schedule-read SCHEDULE_ID
gemini-webapi --cookies-json cookies.json tasks schedule-create "Daily brief" "Summarize today's news" --schedule-spec '[[5]]' --timezone Asia/Saigon
gemini-webapi --cookies-json cookies.json tasks schedule-pause SCHEDULE_ID
gemini-webapi --cookies-json cookies.json tasks schedule-resume SCHEDULE_ID
gemini-webapi --cookies-json cookies.json tasks schedule-delete SCHEDULE_ID

# Notebooks
gemini-webapi --cookies-json cookies.json notebooks list
gemini-webapi --cookies-json cookies.json notebooks create "Project Research" --type organize
gemini-webapi --cookies-json cookies.json notebooks get NOTEBOOK_ID
gemini-webapi --cookies-json cookies.json notebooks update NOTEBOOK_ID --instructions "Be concise" --memory off
gemini-webapi --cookies-json cookies.json notebooks chats NOTEBOOK_ID --limit 20
gemini-webapi --cookies-json cookies.json notebooks attach c_abc123 NOTEBOOK_ID
gemini-webapi --cookies-json cookies.json notebooks detach c_abc123
gemini-webapi --cookies-json cookies.json notebooks delete NOTEBOOK_ID
gemini-webapi --cookies-json cookies.json ask --notebook NOTEBOOK_ID "Summarize this project"
gemini-webapi --cookies-json cookies.json reply --notebook NOTEBOOK_ID c_abc123 "Continue"
gemini-webapi --cookies-json cookies.json list --notebook NOTEBOOK_ID

# Account diagnostics (status, abuse markers, extra feature quota, available models)
gemini-webapi --cookies-json cookies.json inspect
```

`ask`, `reply`, and `edit` stream by default; add `--no-stream` for a single final response. `quota` prints the `/usage` pools and extra feature quota, while `UsageLimitExceededError` from the library logs/format the recovery time in local time and UTC.

### Deep Research Workflow

The CLI supports Gemini's Deep Research feature — an autonomous research agent that browses the web, analyzes sources, and produces a comprehensive report.

```sh
# 1. Submit a research task. Prints the chat ID to poll later.
gemini-webapi --cookies-json cookies.json research send --prompt "AI chip competition 2025"

# 2. Check progress until the report is attached
gemini-webapi --cookies-json cookies.json research check c_abc123

# 3. Fetch the full markdown report
gemini-webapi --cookies-json cookies.json research get c_abc123

# 4. Save result to a file (markdown or JSON)
gemini-webapi --cookies-json cookies.json research get c_abc123 --output report.md
gemini-webapi --cookies-json cookies.json research get c_abc123 --output report.json --format json

# 5. Export the finished report into a Notebook as a source
gemini-webapi --cookies-json cookies.json research export-notebook c_abc123 NOTEBOOK_ID
```

## References

[Google AI Studio](https://ai.google.dev/tutorials/ai-studio_quickstart)

[acheong08/Bard](https://github.com/acheong08/Bard)

## Stargazers

<p align="center">
    <a href="https://star-history.com/#HanaokaYuzu/Gemini-API">
        <img src="https://api.star-history.com/svg?repos=HanaokaYuzu/Gemini-API&type=Date" width="75%" alt="Star History Chart"></a>
</p>
