import re
from typing import Any

import msgspec
from pydantic import BaseModel, Field, model_validator

from gemini_webapi.constants import GRPC, MODEL_PREFIX_RE
from gemini_webapi.utils.parsing import extract_json_from_response, get_nested_value

_DISPLAY_VERSION_PREFIX_RE = re.compile(
    r"^(?:gemini[\s-]+(?:[0-9]+(?:\.[0-9]+)?[\s-]+)?|[0-9]+(?:\.[0-9]+)?[\s-]+)",
    re.IGNORECASE,
)

# Fallback mode-category values for manually built models. Values discovered
# through RPC are derived from the model number and take precedence.
_MODE_CATEGORIES = {
    "hydrogen": 1,
    "neon": 3,
    "carbon": 8,
    "auto": 6,
}
_MODE_ALIASES_BY_NUMBER = {
    1: ("hydrogen",),
    3: ("neon",),
    6: ("auto",),
    8: ("carbon",),
}


class AvailableModel(BaseModel):
    """Available model resolved dynamically from the Gemini RPC API.

    Combines model identity, display info, and request header building
    into a single class. Headers are constructed at runtime from
    `model_id` and internal capacity attributes so the library stays
    up-to-date with new models without code changes.

    Parameters
    ----------
    model_id: `str`
        Hex identifier of the model.
    model_name: `str`
        Stable English identifier of the model, independent of the account
        language. Suitable for model selection, logging and API responses.
    display_name: `str`
        Localised display name shown in the Gemini web UI. Display only; never
        used when building requests.
    description: `str`
        Brief description of the model's capabilities.
    capacity: `int`
        Internal tier/capacity value.
    capacity_field: `int`
        Internal proto field number.
    model_number: `int`
        Internal model number mirrored into generation request payloads.
    mode_category: `int`
        Web mode category sent in request field 80 (Hydrogen=1, Neon=3,
        Carbon=8, Auto=4). ``0`` leaves the field out.
    is_available: `bool`, optional
        Whether this session may select the model. True for every model an account is shown;
        false for all but the default model of a guest session. Defaults to `True`.
    aliases: `list[str]`, optional
        Alternative names and identifiers matching this model.

    """

    model_id: str
    model_name: str
    display_name: str
    description: str
    capacity: int
    capacity_field: int = 12
    model_number: int = 1
    mode_category: int = 0
    is_available: bool = True
    aliases: list[str] = []
    slug: str = ""
    capability_ids: list[int] = Field(default_factory=list)
    thinking: bool = False

    def __str__(self) -> str:
        return self.model_name or self.display_name

    @model_validator(mode="after")
    def _fill_mode_category(self) -> "AvailableModel":
        """Derive the web mode category for models built without ``from_rpc``."""
        if not self.mode_category:
            text = f"{self.model_name} {self.display_name} {self.slug}".lower()
            for token, category in _MODE_CATEGORIES.items():
                if token in text:
                    self.mode_category = category
                    break
        return self

    def __repr__(self) -> str:
        return (
            f"AvailableModel(model_id={self.model_id!r}, "
            f"model_name={self.model_name!r}, description={self.description!r})"
        )

    @staticmethod
    def compute_capacity(tier_flags: list, capability_flags: list) -> tuple[int, int]:
        """Derive the model-header capacity field from account flags.

        ``tier`` (proto field 12) is derived from ``part_body[16]`` and
        ``part_body[17]``; ``promo`` (proto field 13) comes from tier flags
        21/22. Tier 3 and 6 override promo; other tiers defer to a non-zero
        promo. Proto fields 12 and 13 form a oneof.

        Parameters
        ----------
        tier_flags : `list`
            Account tier flags from `part_body[16]`.
        capability_flags : `list`
            Account capabilities from `part_body[17]`.

        Returns
        -------
        `tuple[int, int]`
            A tuple of (value, proto_field) for header construction.

        """
        if 16 in tier_flags or 106 in capability_flags:
            tier = 3
        elif 198 in capability_flags:
            tier = 6
        elif 8 in tier_flags or (19 in capability_flags and 106 not in capability_flags):
            tier = 2
        elif 115 in capability_flags:
            tier = 4
        else:
            tier = 1

        if 21 in tier_flags:
            promo = 1
        elif 22 in tier_flags:
            promo = 2
        else:
            promo = 0

        if tier in (3, 6):
            return tier, 12
        if promo:
            return promo, 13
        return tier, 12

    @classmethod
    def _derive_name_and_aliases(
        cls,
        model_id: str,
        category_name: str,
        display_name: str,
        slug: str = "",
        model_number: int = 0,
    ) -> tuple[str, list[str]]:
        """Derive canonical `model_name` and lookup `aliases` dynamically and generically
        without hardcoded model or category names. Known mode numbers map to
        stable English identifiers regardless of the account language.
        """
        aliases_set: set[str] = set()

        if model_id:
            aliases_set.add(model_id.lower())

        cat_clean = category_name.strip()
        disp_clean = display_name.strip()
        slug_clean = slug.strip().lower()

        mode_labels = _MODE_ALIASES_BY_NUMBER.get(model_number, ())
        for label in mode_labels:
            aliases_set.update({label, f"gemini-{label}"})

        slug_short = ""
        if slug_clean and (slug_short := MODEL_PREFIX_RE.sub("", slug_clean).strip("-")):
            aliases_set.add(slug_short)
            aliases_set.add(f"gemini-{slug_short}")

        cat_slug = cat_clean.lower().replace(" ", "-")
        if cat_clean:
            aliases_set.add(cat_clean.lower())
            aliases_set.add(cat_slug)
            aliases_set.add(f"gemini-{cat_slug}")

        disp_base = _DISPLAY_VERSION_PREFIX_RE.sub("", disp_clean).strip()
        disp_slug = ""
        if disp_base:
            disp_slug = disp_base.lower().replace(" ", "-")
            aliases_set.add(disp_base.lower())
            aliases_set.add(disp_slug)
            aliases_set.add(f"gemini-{disp_slug}")

        if mode_labels:
            primary_name = f"gemini-{mode_labels[0]}"
        elif slug_short and slug_short.isascii():
            primary_name = f"gemini-{slug_short}"
        elif cat_clean:
            primary_name = f"gemini-{cat_slug}"
        elif disp_base:
            primary_name = f"gemini-{disp_slug}"
        else:
            primary_name = f"gemini-{model_id}"

        aliases_set.add(primary_name)
        return primary_name, sorted(aliases_set)

    @classmethod
    def from_rpc(
        cls,
        model_data: list,
        capacity: int = 1,
        capacity_field: int = 12,
        unavailable: bool = False,
        slug: str = "",
    ) -> "AvailableModel | None":
        """Dynamically construct an :class:`AvailableModel` instance from a single model list item in RPC part_body[15].

        Pass `unavailable` for a model this session may not select - every model but the first
        for a guest. It is the only thing that clears `is_available`.
        """
        if not isinstance(model_data, list) or not model_data:
            return None

        model_id = get_nested_value(model_data, [0], "")
        if not model_id or not isinstance(model_id, str):
            return None

        category_name = str(
            get_nested_value(model_data, [1], "") or get_nested_value(model_data, [10], "")
        )
        display_name = str(
            get_nested_value(model_data, [11], "")
            or get_nested_value(model_data, [19], "")
            or get_nested_value(model_data, [1], "")
        )
        description = str(
            get_nested_value(model_data, [12], "") or get_nested_value(model_data, [2], "")
        )

        raw_number = get_nested_value(model_data, [17])
        if isinstance(raw_number, int):
            model_number = raw_number
            mode_name_number = raw_number
        else:
            raw_secondary = get_nested_value(model_data, [9])
            model_number = raw_secondary if isinstance(raw_secondary, int) else 1
            mode_name_number = 0

        # Only the session decides - an account may use every model it is shown, a guest may
        # only use the default one.
        is_available = not unavailable

        model_name, aliases = cls._derive_name_and_aliases(
            model_id=model_id,
            category_name=category_name,
            display_name=display_name,
            slug=slug,
            model_number=mode_name_number,
        )
        raw_thinking = get_nested_value(model_data, [15])
        if isinstance(raw_thinking, bool):
            thinking = raw_thinking
        else:
            thinking = any(
                token in f"{category_name} {display_name}".lower()
                for token in ("neon", "thinking", "carbon")
            )
        mode_category = model_number if isinstance(model_number, int) and model_number > 0 else 0
        if not mode_category:
            mode_text = f"{category_name} {display_name} {slug}".lower()
            mode_category = next(
                (category for token, category in _MODE_CATEGORIES.items() if token in mode_text),
                0,
            )

        return cls(
            model_id=model_id,
            model_name=model_name,
            display_name=display_name or category_name or model_id,
            description=description,
            capacity=capacity,
            capacity_field=capacity_field,
            model_number=model_number,
            mode_category=mode_category,
            is_available=is_available,
            aliases=aliases,
            slug=slug,
            thinking=thinking,
        )

    @classmethod
    def parse_models_from_rpc(
        cls,
        payload_data: Any,
        target_id: str = GRPC.GET_USER_STATUS,
        unauthenticated: bool = False,
    ) -> list["AvailableModel"]:
        """Parse all available models from an RPC response (raw string or nested JSON structure)."""
        if isinstance(payload_data, str):
            frames = extract_json_from_response(payload_data)
        elif isinstance(payload_data, list):
            frames = payload_data
        else:
            return []

        models: list[AvailableModel] = []
        for part in frames:
            part_body = None
            if isinstance(part, list) and len(part) >= 3:
                rpc_id = get_nested_value(part, [1])
                if target_id and rpc_id and rpc_id != target_id:
                    continue

                body_str = get_nested_value(part, [2])
                if isinstance(body_str, str):
                    try:
                        part_body = msgspec.json.decode(body_str)
                    except Exception:
                        part_body = None
                elif isinstance(body_str, list):
                    part_body = body_str

            if part_body is None and isinstance(part, list):
                part_body = part

            if isinstance(part_body, list):
                models_list = get_nested_value(part_body, [15])
                if isinstance(models_list, list):
                    tier_flags = get_nested_value(part_body, [16], [])
                    tier_flags = tier_flags if isinstance(tier_flags, list) else []
                    capability_flags = get_nested_value(part_body, [17], [])
                    capability_flags = (
                        capability_flags if isinstance(capability_flags, list) else []
                    )
                    capacity, capacity_field = cls.compute_capacity(tier_flags, capability_flags)

                    for m_data in models_list:
                        if m_instance := cls.from_rpc(
                            model_data=m_data,
                            capacity=capacity,
                            capacity_field=capacity_field,
                            # Guest sessions may only use the default model, listed first
                            unavailable=unauthenticated and bool(models),
                        ):
                            models.append(m_instance)
                    if models:
                        break
        return models
