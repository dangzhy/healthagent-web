"""Session-local reuse of *unreviewed* full-report drafts, never final answers."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from core.schemas import AgentSection


@dataclass
class Draft:
    context: dict
    section: AgentSection
    mock: bool
    producer: type


@dataclass
class DraftCache:
    """Only the preceding full plan is eligible. Nothing is serialized."""

    entries: dict[str, Draft] = field(default_factory=dict)

    def lookup(self, name: str, context: dict, mock: bool, producer: type) -> tuple[AgentSection | None, list[str]]:
        previous = self.entries.get(name)
        if not previous or previous.mock != mock or previous.producer is not producer:
            return None, ["cold"]
        changed = self.changed_keys(previous.context, context)
        if changed:
            return None, changed
        return deepcopy(previous.section), []

    @staticmethod
    def changed_keys(old: dict, new: dict) -> list[str]:
        return sorted(
            key for key in old.keys() | new.keys()
            if key not in old or key not in new or old[key] != new[key]
        )
