"""LLM-driven automated Checklist Rubric generator from task descriptions and few-shot examples."""

from __future__ import annotations

import re
from typing import Any

from judgelab.models import (
    ChecklistItem,
    RubricDimension,
    RubricLintReport,
    RubricMode,
    RubricSpec,
    RubricStatus,
)
from judgelab.providers.base import BaseJudgeProvider
from judgelab.rubric.linter import lint_rubric


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:40] or "custom_rubric"


class RubricGenerator:
    """Synthesizes structured, checklist-based Rubrics from task descriptions + expert examples."""

    def __init__(self, provider: BaseJudgeProvider) -> None:
        self.provider = provider

    async def generate(
        self,
        task_description: str,
        *,
        rubric_id: str | None = None,
        task_type: str = "agent_general",
        mode: RubricMode = RubricMode.POINTWISE,
        examples: list[dict[str, Any]] | None = None,
        author: str = "rubric-generator",
    ) -> tuple[RubricSpec, RubricLintReport]:
        system_prompt = (
            "You are an expert AI Evaluation Architect. Design a concise, verifiable checklist Rubric "
            "for LLM-as-a-Judge. Return strict JSON with keys: name, description, anti_bias_rules (list[str]), "
            "dimensions (list of {name, weight, description, checklist: [{item_id, criterion, weight, critical}], "
            "anchor_examples: {'1': ..., '3': ..., '5': ...}}). Dimension weights MUST sum to 1.0."
        )
        ex_text = ""
        if examples:
            ex_lines = [
                f"- Prompt: {e.get('prompt', '')[:120]} | Response: {e.get('response_a', e.get('response', ''))[:120]} | Score: {e.get('human_score_a', e.get('score', ''))}"
                for e in examples[:6]
            ]
            ex_text = "\n\nExpert Annotated Examples:\n" + "\n".join(ex_lines)

        user_prompt = f"Task Description: {task_description}\nEvaluation Mode: {mode.value}{ex_text}"
        raw = await self.provider.generate_json(system_prompt, user_prompt)

        dimensions: list[RubricDimension] = []
        raw_dims = raw.get("dimensions") or []
        total_w = sum(float(d.get("weight", 1.0)) for d in raw_dims) or 1.0
        for idx, d in enumerate(raw_dims):
            norm_w = round(float(d.get("weight", 1.0)) / total_w, 4)
            items = [
                ChecklistItem(
                    item_id=str(it.get("item_id", f"d{idx+1}_i{j+1}")),
                    criterion=str(it.get("criterion", "Verify requirement")),
                    weight=float(it.get("weight", 1.0)),
                    critical=bool(it.get("critical", False)),
                )
                for j, it in enumerate(d.get("checklist") or [])
            ]
            dimensions.append(
                RubricDimension(
                    name=str(d.get("name", f"dimension_{idx+1}")),
                    weight=norm_w,
                    description=str(d.get("description", "")),
                    checklist=items,
                    anchor_examples={str(k): str(v) for k, v in (d.get("anchor_examples") or {}).items()},
                )
            )
        # Ensure exact 1.0 sum on last dimension
        if dimensions:
            diff = round(1.0 - sum(d.weight for d in dimensions), 4)
            dimensions[-1].weight = round(max(0.01, dimensions[-1].weight + diff), 4)

        spec = RubricSpec(
            rubric_id=rubric_id or _slugify(task_type + "_" + task_description[:24]),
            version="1.0.0",
            name=str(raw.get("name", f"Rubric for {task_type}")),
            task_type=task_type,
            mode=mode,
            status=RubricStatus.DRAFT,
            author=author,
            description=str(raw.get("description", task_description)),
            anti_bias_rules=[str(r) for r in (raw.get("anti_bias_rules") or [])],
            dimensions=dimensions,
            changelog="Initial auto-generated draft.",
        )
        lint_report = lint_rubric(spec)
        return spec, lint_report
