from collections.abc import ItemsView, Iterable, Iterator, KeysView, Mapping, ValuesView
from textwrap import shorten

from pydantic import BaseModel


class Skill(BaseModel):
    """A Gemini managed skill (the replacement for deprecated Gems).

    Fields mirror the managed-skill proto returned by
    ``BardFrontendService.ListManagedSkills`` (``cCSu7``) and
    ``GetManagedSkill`` (``pvBRnd``).
    """

    id: str
    name: str
    description: str | None = None
    instructions: str | None = None
    enabled: bool = True
    version_id: str | None = None
    drive_id: str | None = None
    origin: int = 0
    is_draft: bool = False

    def __str__(self) -> str:
        return f"Skill(id={self.id!r}, name={self.name!r}, enabled={self.enabled!r})"

    def __repr__(self) -> str:
        desc = shorten(self.description, width=100) if self.description else "No description"
        return f"Skill(id={self.id!r}, name={self.name!r}, description={desc!r}, enabled={self.enabled})"


class SkillJar:
    """Mapping-like collection of :class:`Skill` objects keyed by skill id."""

    def __init__(self, skills: Iterable[tuple[str, Skill]] | Mapping[str, Skill] | None = None):
        self._skills: dict[str, Skill] = dict(skills) if skills is not None else {}

    def __iter__(self) -> Iterator[Skill]:
        return iter(self._skills.values())

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, id: object) -> bool:
        return id in self._skills

    def __getitem__(self, id: str) -> Skill:
        return self._skills[id]

    def __setitem__(self, id: str, skill: Skill) -> None:
        self._skills[id] = skill

    def __delitem__(self, id: str) -> None:
        del self._skills[id]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SkillJar):
            return self._skills == other._skills
        return NotImplemented

    def __repr__(self) -> str:
        return f"SkillJar({self._skills!r})"

    def keys(self) -> KeysView[str]:
        return self._skills.keys()

    def values(self) -> ValuesView[Skill]:
        return self._skills.values()

    def items(self) -> ItemsView[str, Skill]:
        return self._skills.items()

    def get(
        self,
        id: str | None = None,
        name: str | None = None,
        default: Skill | None = None,
    ) -> Skill | None:
        assert id is not None or name is not None, (
            "At least one of skill id or name must be provided."
        )
        if id is not None:
            candidate = self._skills.get(id)
            if candidate is not None:
                return candidate if name is None or candidate.name == name else default
            return default
        return next((skill for skill in self.values() if skill.name == name), default)

    def filter(self, enabled: bool | None = None, name: str | None = None) -> "SkillJar":
        filtered = SkillJar()
        for skill_id, skill in self.items():
            if enabled is not None and skill.enabled != enabled:
                continue
            if name is not None and skill.name != name:
                continue
            filtered[skill_id] = skill
        return filtered
