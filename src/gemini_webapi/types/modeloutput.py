from textwrap import shorten

from pydantic import BaseModel

from .artifact import CanvasArtifact
from .candidate import Candidate
from .citation import Citation
from .followup import FollowUpSuggestion
from .image import Image
from .research import DeepResearchDocument, DeepResearchPlan
from .task import TaskProgress
from .video import GeneratedMedia, GeneratedVideo


class ModelOutput(BaseModel):
    """Classified output from gemini.google.com

    Parameters
    ----------
    metadata: `list[str]`
        List of chat metadata `[cid, rid, rcid]`, can be shorter than 3 elements, like `[cid, rid]` or `[cid]` only
    candidates: `list[Candidate]`
        List of all candidates returned from gemini
    chosen: `int`, optional
        Index of the chosen candidate, by default will choose the first one

    """

    metadata: list[str]
    candidates: list[Candidate]
    chosen: int = 0

    def __str__(self) -> str:
        return shorten(self.text, width=100)

    def __repr__(self) -> str:
        return f"ModelOutput(metadata={self.metadata!r}, chosen={self.chosen!r}, candidates={self.candidates!r})"

    @property
    def rcid(self) -> str:
        return self.candidates[self.chosen].rcid

    @property
    def text(self) -> str:
        return self.candidates[self.chosen].text

    @property
    def text_delta(self) -> str:
        return self.candidates[self.chosen].text_delta or ""

    @property
    def thoughts(self) -> str | None:
        return self.candidates[self.chosen].thoughts

    @property
    def thoughts_delta(self) -> str:
        return self.candidates[self.chosen].thoughts_delta or ""

    @property
    def images(self) -> list[Image]:
        return self.candidates[self.chosen].images

    @property
    def videos(self) -> list[GeneratedVideo]:
        return self.candidates[self.chosen].generated_videos

    @property
    def media(self) -> list[GeneratedMedia]:
        return self.candidates[self.chosen].generated_media

    @property
    def canvas_artifacts(self) -> list[CanvasArtifact]:
        return self.candidates[self.chosen].canvas_artifacts

    @property
    def citations(self) -> list[Citation]:
        return self.candidates[self.chosen].citations

    @property
    def follow_ups(self) -> list[FollowUpSuggestion]:
        return self.candidates[self.chosen].follow_ups

    @property
    def deep_research_plan(self) -> DeepResearchPlan | None:
        return self.candidates[self.chosen].deep_research_plan

    @property
    def deep_research_document(self) -> DeepResearchDocument | None:
        return self.candidates[self.chosen].deep_research_document

    @property
    def task_progress(self) -> TaskProgress | None:
        """Task progress events when this answer came from Tasks mode."""
        return self.candidates[self.chosen].task_progress

    @property
    def completion_status(self) -> int | None:
        """Raw completion status of the chosen candidate (`1` running, `2` finished)."""
        return self.candidates[self.chosen].completion_status
