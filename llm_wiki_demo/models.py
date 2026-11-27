from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PageType = Literal["index", "entity", "concept", "method", "comparison", "analysis"]
PAGE_TYPES = frozenset({"index", "entity", "concept", "method", "comparison", "analysis"})
CONFLICT_TYPES = frozenset({"human_conclusion", "opinion", "fact"})
SEVERITIES = frozenset({"high", "medium", "low"})
STATES = frozenset({"fixed", "unfixed"})


@dataclass(frozen=True)
class Source:
    source_id: str
    path: str
    content: str
    sha256: str
    line_count: int

    def numbered_content(self) -> str:
        return "\n".join(f"{index}: {line}" for index, line in enumerate(self.content.splitlines(), 1))


@dataclass(frozen=True)
class PagePlan:
    path: str
    title: str
    page_type: str
    description: str
    source_ids: tuple[str, ...]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Claim:
    claim_id: str
    source_id: str
    line_start: int
    line_end: int
    subject: str
    attribute: str
    scope: str
    value: str
    statement: str


@dataclass
class Conflict:
    match_text: str
    problem_description: str
    reason: str
    severity: str
    state: str
    begin_time: int
    fix_plan: str
    fix_time: int | None
    resolution_basis: str
    conflict_type: str
    resolved_by: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Conflict":
        required = {
            "match_text",
            "problem_description",
            "reason",
            "severity",
            "state",
            "begin_time",
            "fix_plan",
            "fix_time",
            "resolution_basis",
            "conflict_type",
            "resolved_by",
        }
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise ValueError(f"conflict fields mismatch; missing={missing}, extra={extra}")
        record = cls(**value)
        record.validate()
        return record

    def validate(self) -> None:
        for name in (
            "match_text",
            "problem_description",
            "reason",
            "fix_plan",
            "resolution_basis",
            "conflict_type",
            "resolved_by",
        ):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"conflict {name} must be text")
        if not self.match_text or not self.problem_description or not self.reason:
            raise ValueError("conflict match_text, problem_description and reason are required")
        if self.severity not in SEVERITIES:
            raise ValueError(f"invalid conflict severity: {self.severity}")
        if self.state not in STATES:
            raise ValueError(f"invalid conflict state: {self.state}")
        if self.conflict_type not in CONFLICT_TYPES:
            raise ValueError(f"invalid conflict type: {self.conflict_type}")
        if not isinstance(self.begin_time, int) or self.begin_time < 0:
            raise ValueError("begin_time must be a non-negative Unix second")
        if self.state == "unfixed":
            if self.fix_time is not None or self.fix_plan or self.resolution_basis or self.resolved_by:
                raise ValueError("unfixed conflicts cannot contain resolution fields")
        else:
            if not isinstance(self.fix_time, int) or self.fix_time < self.begin_time:
                raise ValueError("fixed conflict fix_time must be after begin_time")
            if not self.fix_plan or not self.resolution_basis or not self.resolved_by:
                raise ValueError("fixed conflicts require resolution fields")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class RenderedPage:
    path: str
    title: str
    page_type: str
    description: str
    tags: tuple[str, ...]
    source_ids: tuple[str, ...]
    body: str
    conflicts: tuple[Conflict, ...] = ()
    extra_frontmatter: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompileResult:
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    run_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

