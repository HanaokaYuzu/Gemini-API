from typing import Literal

from pydantic import BaseModel, ConfigDict


class FollowUpSuggestion(BaseModel):
    """A suggested follow-up or elicitation query attached to a reply.

    Parameters
    ----------
    label: `str`
        Short label shown on the suggestion button in the web UI.
    query: `str`
        Prompt sent when the user accepts the suggestion.
    query_intent: `str`, optional
        Frontend intent identifier for ``"follow_up"`` cards, for example
        ``"CANVAS_QUIZ"``. Ignored for elicitation cards.
    kind: `str`, optional
        Follow-up card family: ``"follow_up"`` for ``<FollowUp .../>`` tags or
        ``"elicitation"`` for ``<Elicitation .../>`` entries.
    group_message: `str`, optional
        Group heading shown above elicitation suggestions, if any. This is
        response/display metadata and is not sent back in follow-up requests.

    """

    model_config = ConfigDict(extra="forbid")

    label: str
    query: str
    query_intent: str = ""
    kind: Literal["follow_up", "elicitation"] = "follow_up"
    group_message: str = ""
