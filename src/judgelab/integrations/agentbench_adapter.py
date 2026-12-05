"""Drop-in adapter allowing Project 1 (AgentBench-Lite) to delegate LLM-as-a-Judge calls to JudgeLab."""

from __future__ import annotations

from typing import Any

import httpx

from judgelab.cascade.router import CascadeRouter
from judgelab.models import GoldenSample, RubricSpec


class CalibratedLLMGrader:
    """
    In-process calibrated grader compatible with AgentBench-Lite's 4-layer grader pipeline.
    Returns normalized score in [0.0, 1.0], pass boolean, confidence, tier used, and cost.
    """

    def __init__(
        self,
        router: CascadeRouter,
        rubric: RubricSpec | None = None,
        pass_threshold_score: int = 4,
    ) -> None:
        self.router = router
        self.rubric = rubric
        self.pass_threshold_score = pass_threshold_score

    async def grade(
        self,
        prompt: str,
        agent_output: str,
        *,
        task_id: str = "task-0",
        candidate_family: str = "unknown",
        high_stakes: bool = False,
    ) -> dict[str, Any]:
        sample = GoldenSample(
            sample_id=task_id,
            domain="agent_trajectory",
            prompt=prompt,
            response_a=agent_output,
            model_family_a=candidate_family,
            human_score_a=3,
            high_stakes=high_stakes,
        )
        decision = await self.router.judge_single(
            sample,
            rubric=self.rubric,
            enqueue_hitl=True,
            simulate_human_on_tier3=False,
        )
        norm_score = round((decision.final_score - 1) / 4.0, 4)
        return {
            "grader": "judgelab_calibrated_cascade",
            "task_id": task_id,
            "score_1_to_5": decision.final_score,
            "score": norm_score,
            "passed": decision.final_score >= self.pass_threshold_score,
            "tier": decision.final_tier,
            "tier1_confidence": decision.tier1_confidence,
            "tier2_confidence": decision.tier2_confidence,
            "escalated_reason": decision.escalated_reason,
            "cost_usd": decision.total_cost_usd,
        }


class JudgeLabHTTPClient:
    """HTTP client for AgentBench-Lite to call a running JudgeLab server (`judgelab serve`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def score(
        self,
        prompt: str,
        response: str,
        *,
        rubric_id: str = "agent_general_pointwise",
        candidate_family: str = "unknown",
        high_stakes: bool = False,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/api/v1/judge/score",
                json={
                    "prompt": prompt,
                    "response": response,
                    "rubric_id": rubric_id,
                    "candidate_family": candidate_family,
                    "high_stakes": high_stakes,
                },
            )
            resp.raise_for_status()
            return resp.json()
