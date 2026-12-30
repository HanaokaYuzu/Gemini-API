from pydantic import BaseModel


class CanvasArtifact(BaseModel):
    """A Canvas file artifact attached to a Gemini response."""

    url: str
    filename: str
    title: str = ""
