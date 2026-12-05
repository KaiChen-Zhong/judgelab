"""HITL Review Queue service, Golden Set data flywheel feedback, and Label Studio adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from judgelab.models import GoldenSample, HITLItem
from judgelab.storage import JudgeLabStorage


class HITLQueueService:
    """Manages human adjudication of escalated cases, Label Studio I/O, and Golden Set feedback."""

    def __init__(self, storage: JudgeLabStorage) -> None:
        self.storage = storage

    async def list_items(self, status: str | None = None, limit: int = 100) -> list[HITLItem]:
        return await self.storage.list_hitl(status=status, limit=limit)

    async def adjudicate(
        self,
        item_id: str,
        human_score: int,
        reviewer: str,
        notes: str = "",
        *,
        feedback_golden_path: str | Path | None = None,
    ) -> HITLItem:
        if not (1 <= human_score <= 5):
            raise ValueError("human_score must be an integer between 1 and 5.")
        resolved = await self.storage.resolve_hitl(item_id, human_score, reviewer, notes)
        if resolved is None:
            raise KeyError(f"HITL item '{item_id}' not found.")

        # Optional data flywheel: append adjudicated record to Golden Set JSONL
        if feedback_golden_path is not None:
            path = Path(feedback_golden_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            gs = GoldenSample(
                sample_id=f"HITL-FB-{resolved.item_id}",
                domain=resolved.domain,
                prompt=resolved.prompt,
                response_a=resolved.response_a,
                response_b=resolved.response_b,
                human_score_a=human_score,
                human_annotator_scores=[human_score],
                difficulty="hard",
                split="test",
            )
            with path.open("a", encoding="utf-8") as f:
                f.write(gs.model_dump_json() + "\n")
        return resolved

    @staticmethod
    def export_to_label_studio(items: list[HITLItem]) -> list[dict[str, Any]]:
        """Convert HITL queue items into Label Studio JSON task import format."""
        tasks: list[dict[str, Any]] = []
        for item in items:
            tasks.append(
                {
                    "id": item.item_id,
                    "data": {
                        "sample_id": item.sample_id,
                        "domain": item.domain,
                        "prompt": item.prompt,
                        "response_a": item.response_a,
                        "response_b": item.response_b,
                        "tier1_score": item.tier1_score,
                        "tier1_confidence": item.tier1_confidence,
                        "tier2_score": item.tier2_score,
                        "tier2_confidence": item.tier2_confidence,
                        "escalation_reason": item.escalation_reason,
                    },
                    "predictions": [
                        {
                            "model_version": "judgelab-cascade",
                            "score": item.tier2_confidence or item.tier1_confidence or 0.5,
                            "result": [
                                {
                                    "from_name": "rating",
                                    "to_name": "response_a",
                                    "type": "rating",
                                    "value": {"rating": item.tier2_score or item.tier1_score or 3},
                                }
                            ],
                        }
                    ],
                }
            )
        return tasks

    async def import_from_label_studio(
        self, ls_export_json: list[dict[str, Any]], default_reviewer: str = "label-studio"
    ) -> list[HITLItem]:
        """Ingest completed annotations exported from Label Studio JSON."""
        resolved_items: list[HITLItem] = []
        for task in ls_export_json:
            item_id = str(task.get("id") or task.get("data", {}).get("item_id", ""))
            annotations = task.get("annotations") or []
            if not item_id or not annotations:
                continue
            ann = annotations[-1]
            rating = None
            notes = ""
            for res in ann.get("result") or []:
                val = res.get("value") or {}
                if "rating" in val:
                    rating = int(val["rating"])
                elif "choices" in val and val["choices"]:
                    try:
                        rating = int(val["choices"][0])
                    except ValueError:
                        pass
                elif "text" in val and val["text"]:
                    notes = str(val["text"][0])
            if rating is not None and 1 <= rating <= 5:
                reviewer = str(ann.get("completed_by") or default_reviewer)
                updated = await self.storage.resolve_hitl(item_id, rating, reviewer, notes)
                if updated is not None:
                    resolved_items.append(updated)
        return resolved_items
