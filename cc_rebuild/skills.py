"""On-demand Skill Registry (s07 + s15).

Only skill names and one-line descriptions are placed in the system prompt;
full SKILL.md bodies are loaded lazily via `load_skill(name)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return {}, text

    closing_index = next(
        (
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.rstrip("\r\n") == "---"
        ),
        None,
    )
    if closing_index is None:
        return {}, text

    frontmatter = "".join(lines[1:closing_index])
    body = "".join(lines[closing_index + 1 :]).strip()
    meta: dict[str, Any] = {}
    if yaml is not None:
        try:
            loaded = yaml.safe_load(frontmatter) or {}
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}
    else:
        for line in frontmatter.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                meta[key.strip()] = val.strip().strip('"').strip("'")
    return meta, body


class SkillRegistry:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self._skills: dict[str, dict[str, str]] = {}
        self.scan()

    def scan(self) -> None:
        self._skills.clear()
        if not self.skills_dir.exists():
            return
        skills_root = self.skills_dir.resolve()
        for directory in sorted(self.skills_dir.iterdir()):
            if not directory.is_dir():
                continue
            manifest = directory / "SKILL.md"
            if not manifest.exists():
                continue
            if not manifest.resolve().is_relative_to(skills_root):
                continue
            raw = manifest.read_text(encoding="utf-8", errors="replace")
            meta, body = parse_frontmatter(raw)
            raw_name = meta.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            name = name or directory.name
            raw_desc = meta.get("description")
            desc = raw_desc.strip() if isinstance(raw_desc, str) else ""
            desc = desc or body.split("\n", 1)[0].lstrip("#").strip()
            self._skills[name] = {
                "name": name,
                "description": desc,
                "content": raw,
            }

    def list_catalog(self) -> str:
        if not self._skills:
            return "(no skills found)"
        return "\n".join(
            f"- {skill['name']}: {skill['description']}"
            for skill in self._skills.values()
        )

    def load(self, name: str) -> str:
        skill = self._skills.get(name)
        if not skill:
            available = ", ".join(self._skills.keys()) or "(none)"
            return f"Skill not found: {name}. Available: {available}"
        return skill["content"]

    @property
    def names(self) -> list[str]:
        return list(self._skills.keys())
