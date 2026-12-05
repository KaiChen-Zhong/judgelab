"""Versioned Rubric Registry with YAML seeding, SQLite persistence, approval workflow, and diff."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from judgelab.models import RubricSpec, RubricStatus
from judgelab.rubric.linter import lint_rubric
from judgelab.storage import JudgeLabStorage


class RubricRegistry:
    """Manages versioned Rubrics across YAML seed directory and SQLite database."""

    def __init__(self, storage: JudgeLabStorage, seed_dir: str | Path | None = None) -> None:
        self.storage = storage
        self.seed_dir = Path(seed_dir) if seed_dir else None

    async def sync_from_dir(self, directory: str | Path | None = None) -> list[RubricSpec]:
        target = Path(directory) if directory else self.seed_dir
        loaded: list[RubricSpec] = []
        if not target or not target.exists():
            return loaded
        for path in sorted(target.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not data:
                continue
            spec = RubricSpec.model_validate(data)
            existing = await self.storage.get_rubric(spec.rubric_id, spec.version)
            if existing is None:
                await self.storage.save_rubric(spec)
            loaded.append(spec)
        return loaded

    async def register(self, rubric: RubricSpec) -> RubricSpec:
        await self.storage.save_rubric(rubric)
        return rubric

    async def get(self, rubric_id: str, version: str | None = None) -> RubricSpec | None:
        return await self.storage.get_rubric(rubric_id, version)

    async def list_all(self, status: RubricStatus | None = None) -> list[RubricSpec]:
        return await self.storage.list_rubrics(status=status)

    async def approve(self, rubric_id: str, version: str, approver: str) -> RubricSpec:
        rubric = await self.storage.get_rubric(rubric_id, version)
        if rubric is None:
            raise KeyError(f"Rubric {rubric_id}@{version} not found.")
        lint = lint_rubric(rubric)
        if not lint.passed:
            errs = "; ".join(i.message for i in lint.issues if i.severity == "error")
            raise ValueError(f"Cannot approve rubric with lint errors: {errs}")
        rubric.status = RubricStatus.APPROVED
        rubric.approved_by = approver
        await self.storage.save_rubric(rubric)
        return rubric

    async def deprecate(self, rubric_id: str, version: str) -> RubricSpec:
        rubric = await self.storage.get_rubric(rubric_id, version)
        if rubric is None:
            raise KeyError(f"Rubric {rubric_id}@{version} not found.")
        rubric.status = RubricStatus.DEPRECATED
        await self.storage.save_rubric(rubric)
        return rubric

    @staticmethod
    def diff(old: RubricSpec, new: RubricSpec) -> dict[str, Any]:
        old_dims = {d.name: d for d in old.dimensions}
        new_dims = {d.name: d for d in new.dimensions}
        added_dims = sorted(set(new_dims) - set(old_dims))
        removed_dims = sorted(set(old_dims) - set(new_dims))
        weight_changes = {
            name: {"old": old_dims[name].weight, "new": new_dims[name].weight}
            for name in sorted(set(old_dims) & set(new_dims))
            if abs(old_dims[name].weight - new_dims[name].weight) > 1e-6
        }
        return {
            "rubric_id": new.rubric_id,
            "from_version": old.version,
            "to_version": new.version,
            "added_dimensions": added_dims,
            "removed_dimensions": removed_dims,
            "weight_changes": weight_changes,
            "anti_bias_rules_added": [r for r in new.anti_bias_rules if r not in old.anti_bias_rules],
        }
