"""Reusable skill files extracted from successful work."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from local_agent.datadir import ensure_data_layout, skills_dir
from local_agent.memory import TOKEN_RE
from local_agent.tracing import utc_now

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
SAVE_SKILL_RE = re.compile(
    r"\b(?:save this as a skill|remember how (?:we|you) did this|extract a skill)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class Skill:
    id: str
    name: str
    triggers: list[str] = field(default_factory=list)
    success_count: int = 1
    updated_at: str = ""
    body: str = ""
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


class SkillStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = ensure_data_layout(data_dir)
        self.root = skills_dir(self.data_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[Skill]:
        skills = [self._read(path) for path in sorted(self.root.glob("*.md"))]
        return [skill for skill in skills if skill is not None]

    def get(self, skill_id: str) -> Skill | None:
        path = self.root / f"{_safe_id(skill_id)}.md"
        return self._read(path) if path.is_file() else None

    def save(self, skill: Skill) -> Skill:
        skill.id = _safe_id(skill.id or skill.name)
        skill.updated_at = skill.updated_at or utc_now()
        path = self.root / f"{skill.id}.md"
        path.write_text(render_skill(skill), encoding="utf-8")
        skill.path = str(path)
        return skill

    def delete(self, skill_id: str) -> bool:
        path = self.root / f"{_safe_id(skill_id)}.md"
        if not path.is_file():
            return False
        path.unlink()
        return True

    def retrieve(self, query: str, *, limit: int = 2) -> list[Skill]:
        tokens = set(TOKEN_RE.findall((query or "").lower()))
        if not tokens:
            return []
        scored: list[tuple[int, Skill]] = []
        for skill in self.list():
            haystack = set(TOKEN_RE.findall(" ".join([skill.name, *skill.triggers, skill.body]).lower()))
            score = len(tokens & haystack) + sum(1 for trigger in skill.triggers if trigger.lower() in (query or "").lower())
            if score:
                scored.append((score, skill))
        scored.sort(key=lambda item: (-item[0], -item[1].success_count, item[1].name))
        return [skill for _score, skill in scored[: max(1, limit)]]

    def retrieve_preamble(self, query: str, *, limit: int = 2) -> str:
        hits = self.retrieve(query, limit=limit)
        if not hits:
            return ""
        lines = ["Relevant skills:"]
        for skill in hits:
            excerpt = " ".join(skill.body.split())
            if len(excerpt) > 280:
                excerpt = excerpt[:277] + "..."
            lines.append(f"- {skill.name}: {excerpt}")
        return "\n".join(lines)

    def extract_from_run(
        self,
        task: str,
        output: str,
        *,
        tool_names: list[str] | None = None,
        force: bool = False,
    ) -> Skill | None:
        tools = [name for name in (tool_names or []) if name]
        if not force and len(tools) < 2:
            return None
        if not (task or "").strip() or not (output or "").strip():
            return None
        triggers = _triggers_from_task(task)
        skill_id = _safe_id("-".join(triggers[:4]) or "workflow")
        existing = self.get(skill_id)
        steps = "\n".join(f"{index}. Call `{name}`." for index, name in enumerate(tools, start=1))
        if not steps:
            steps = "1. Follow the previously successful approach."
        body = (
            f"## When to use\n{(task or '').strip()[:400]}\n\n"
            f"## Steps\n{steps}\n\n"
            f"## Last successful outcome\n{(output or '').strip()[:500]}\n"
        )
        if existing:
            existing.success_count += 1
            existing.body = body
            existing.triggers = sorted(set(existing.triggers) | set(triggers))
            existing.updated_at = utc_now()
            return self.save(existing)
        skill = Skill(
            id=skill_id,
            name=_title_from_task(task),
            triggers=triggers,
            success_count=1,
            updated_at=utc_now(),
            body=body,
        )
        return self.save(skill)

    def _read(self, path: Path) -> Skill | None:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        return parse_skill(text, path=path)


def parse_skill(text: str, *, path: Path | None = None) -> Skill:
    match = FRONTMATTER_RE.match(text.strip() + ("\n" if not text.endswith("\n") else ""))
    meta: dict[str, str] = {}
    body = text
    if match:
        for line in match.group(1).splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
        body = match.group(2).strip()
    triggers = [item.strip() for item in (meta.get("triggers") or "").split(",") if item.strip()]
    skill_id = meta.get("id") or (path.stem if path else "skill")
    return Skill(
        id=skill_id,
        name=meta.get("name") or skill_id,
        triggers=triggers,
        success_count=int(meta.get("success_count") or 1),
        updated_at=meta.get("updated_at") or "",
        body=body,
        path=str(path) if path else "",
    )


def render_skill(skill: Skill) -> str:
    triggers = ", ".join(skill.triggers)
    return (
        "---\n"
        f"id: {skill.id}\n"
        f"name: {skill.name}\n"
        f"triggers: {triggers}\n"
        f"success_count: {skill.success_count}\n"
        f"updated_at: {skill.updated_at or utc_now()}\n"
        "---\n\n"
        f"{skill.body.strip()}\n"
    )


def wants_skill_save(text: str) -> bool:
    return bool(SAVE_SKILL_RE.search(text or ""))


def _triggers_from_task(task: str) -> list[str]:
    stop = {"the", "and", "for", "with", "from", "that", "this", "please", "into", "your"}
    tokens = [token for token in TOKEN_RE.findall((task or "").lower()) if token not in stop]
    unique: list[str] = []
    for token in tokens:
        if token not in unique:
            unique.append(token)
        if len(unique) >= 8:
            break
    return unique or ["workflow"]


def _title_from_task(task: str) -> str:
    text = " ".join((task or "Workflow").split())
    return text[:60] or "Workflow"


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (value or "skill").lower()).strip("-")
    return (cleaned or "skill")[:60]
