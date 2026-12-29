import html
import re
from pathlib import Path

from pydantic import BaseModel

from gemini_webapi.utils.atomic import atomic_write_bytes

from .citation import Citation

_EXPORT_FORMATS = {"md", "json"}
_INLINE_RE = re.compile(
    r"`([^`]+)`"
    r"|\[cite:\s*([0-9,\s]+)\]"
    r"|\[([^\]]+)\]\(([^)\s]+)\)"
    r"|\*\*([^*]+)\*\*"
    r"|(?<![A-Za-z0-9])_([^_]+)_(?![A-Za-z0-9])"
    r"|\*([^*\n]+)\*"
)
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_TABLE_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_ORDERED_LIST_START_RE = re.compile(r"^\s*\d+[.)]\s+")
_ORDERED_LIST_ITEM_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_UNORDERED_LIST_ITEM_RE = re.compile(r"^\s*[-*+]\s+(.*)$")


def _render_inline(text: str) -> str:
    out: list[str] = []
    pos = 0
    for match in _INLINE_RE.finditer(text):
        out.append(html.escape(text[pos : match.start()]))
        if match.group(1) is not None:
            out.append(f"<code>{html.escape(match.group(1))}</code>")
        elif match.group(2) is not None:
            numbers = [part.strip() for part in match.group(2).split(",") if part.strip()]
            out.append(f"<sup>{html.escape(', '.join(numbers))}</sup>")
        elif match.group(3) is not None:
            label = _render_inline(match.group(3))
            url = html.escape(match.group(4), quote=True)
            out.append(f'<a href="{url}">{label}</a>')
        elif match.group(5) is not None:
            out.append(f"<strong>{_render_inline(match.group(5))}</strong>")
        elif match.group(6) is not None:
            out.append(f"<em>{_render_inline(match.group(6))}</em>")
        else:
            out.append(f"<em>{_render_inline(match.group(7))}</em>")
        pos = match.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in _TABLE_CELL_SPLIT_RE.split(stripped)]


def _is_block_start(line: str) -> bool:
    stripped = line.strip()
    return bool(
        not stripped
        or stripped.startswith(("#", "```", ">", "- ", "* ", "+ "))
        or _ORDERED_LIST_START_RE.match(stripped)
        or stripped in {"---", "***", "___"}
    )


def _markdown_to_html(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            code = html.escape("\n".join(code_lines))
            out.append(f"<pre><code>{code}</code></pre>")
            continue

        if heading := _HEADING_RE.match(stripped):
            level = len(heading.group(1))
            out.append(f"<h{level}>{_render_inline(heading.group(2).strip())}</h{level}>")
            index += 1
            continue

        if "|" in line and index + 1 < len(lines) and _TABLE_SEPARATOR_RE.match(lines[index + 1]):
            headers = _split_table_row(line)
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(_split_table_row(lines[index]))
                index += 1
            header_cells = "".join(f"<th>{_render_inline(cell)}</th>" for cell in headers)
            body_rows = "".join(
                "<tr>" + "".join(f"<td>{_render_inline(cell)}</td>" for cell in row) + "</tr>"
                for row in rows
            )
            out.append(
                f"<table><thead><tr>{header_cells}</tr></thead><tbody>{body_rows}</tbody></table>"
            )
            continue

        if stripped in ("---", "***", "___"):
            out.append("<hr>")
            index += 1
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip().removeprefix(">").strip())
                index += 1
            out.append(f"<blockquote><p>{_render_inline(' '.join(quote_lines))}</p></blockquote>")
            continue

        if _ := _LIST_ITEM_RE.match(line):
            ordered = bool(_ORDERED_LIST_START_RE.match(line))
            items: list[str] = []
            item_re = _ORDERED_LIST_ITEM_RE if ordered else _UNORDERED_LIST_ITEM_RE
            while index < len(lines):
                match = item_re.match(lines[index])
                if not match:
                    break
                items.append(match.group(1).strip())
                index += 1
            tag = "ol" if ordered else "ul"
            rendered = "".join(f"<li>{_render_inline(item)}</li>" for item in items)
            out.append(f"<{tag}>{rendered}</{tag}>")
            continue

        paragraph: list[str] = []
        while index < len(lines) and not _is_block_start(lines[index]):
            paragraph.append(lines[index].strip())
            index += 1
        if paragraph:
            out.append(f"<p>{_render_inline(' '.join(paragraph))}</p>")
        else:
            out.append(f"<p>{_render_inline(stripped)}</p>")
            index += 1
    return "".join(out)


class DeepResearchPlan(BaseModel):
    """Research plan Gemini proposes before starting, and waits for confirmation on.

    `confirm_prompt` is the reply that accepts the plan as it stands; `modify_prompt` is
    the one that asks for changes instead.
    """

    research_id: str | None = None
    title: str | None = None
    query: str | None = None
    steps: list[str] = []
    eta_text: str | None = None
    confirm_prompt: str | None = None
    modify_prompt: str | None = None
    confirmation_url: str | None = None
    metadata: list[str | None] = []
    cid: str | None = None
    response_text: str | None = None
    raw_state: int | None = None

    def __repr__(self) -> str:
        return (
            f"DeepResearchPlan(research_id={self.research_id!r}, title={self.title!r}, "
            f"eta_text={self.eta_text!r}, metadata={self.metadata!r})"
        )


class DeepResearchDocument(BaseModel):
    """Inline document a deep research turn attaches to its reply.

    Gemini delivers the finished report as an immersive document rather than as reply
    text - the reply itself is only a short notice such as "I've completed your research".
    A turn sent while the research is still running carries this container with an empty
    `content`, so a non-empty `content` is what marks the report as ready.

    `content` is markdown, keeping the report's headings, tables and links intact, with
    inline `[cite: N]` markers whose sources are resolved in `sources`.
    """

    id: str | None = None
    title: str | None = None
    content: str = ""
    sources: list[Citation] = []

    def __repr__(self) -> str:
        return (
            f"DeepResearchDocument(id={self.id!r}, title={self.title!r}, "
            f"content={len(self.content)} chars, sources={len(self.sources)})"
        )

    # Reports run to tens of thousands of characters, so neither form prints the body
    __str__ = __repr__

    @property
    def ready(self) -> bool:
        """Whether the document carries a finished report."""
        return bool(self.content.strip())

    @property
    def markdown(self) -> str:
        """The report as a self-contained markdown document.

        The body is returned as Gemini wrote it, followed by a numbered source list so the
        inline `[cite: N]` markers resolve to links once the report leaves the chat.
        """
        if not self.sources:
            return self.content

        lines = [self.content.rstrip(), "", "## Sources", ""]
        lines.extend(
            f"{source.id}. [{source.title or source.url}]({source.url})"
            if source.url
            else f"{source.id}. {source.title or ''}"
            for source in self.sources
        )
        return "\n".join(lines) + "\n"

    def to_html(self) -> str:
        """Render the report as HTML."""

        if not self.ready:
            raise ValueError("Deep research document is not ready.")
        return _markdown_to_html(self.markdown)

    def export_text(self, format: str = "md") -> str:
        """Render the report as ``md`` or ``json``."""
        if not self.ready:
            raise ValueError("Deep research document is not ready.")
        fmt = format.strip().lower().lstrip(".")
        if fmt == "md":
            text = self.markdown
        elif fmt == "json":
            text = self.model_dump_json(indent=2)
        else:
            raise ValueError("format must be one of: md, json")
        return text if text.endswith("\n") else f"{text}\n"

    def export(self, path: str | Path, format: str | None = None) -> str:
        """Write the report to file ``path``; format is inferred from the suffix if omitted."""
        if not self.ready:
            raise ValueError("Deep research document is not ready.")
        destination = Path(path)
        if destination.is_dir() or str(path).endswith(("/", "\\")):
            raise ValueError("Export path must be a file path, not a directory.")
        suffix = destination.suffix.lower().lstrip(".")
        if format is not None:
            fmt = format.strip().lower().lstrip(".")
            if fmt not in _EXPORT_FORMATS:
                raise ValueError("format must be one of: md, json")
            if suffix and suffix != fmt:
                raise ValueError(
                    f"Output extension {destination.suffix!r} does not match format {fmt!r}."
                )
        else:
            fmt = suffix or "md"
            if fmt not in _EXPORT_FORMATS:
                raise ValueError("format must be one of: md, json")
        if not destination.suffix:
            destination = destination.with_suffix(f".{fmt}")
        atomic_write_bytes(destination, self.export_text(fmt).encode("utf-8"))
        return str(destination.resolve())
