from pathlib import Path

from pydantic import BaseModel

from gemini_webapi.utils.atomic import atomic_write_bytes

from .citation import Citation

_EXPORT_FORMATS = {"md", "json"}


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
