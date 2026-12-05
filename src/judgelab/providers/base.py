"""Abstract base class for JudgeLab LLM Judge providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from judgelab.models import JudgeProfile, PairwiseJudgment, PointwiseJudgment, RubricSpec


class BaseJudgeProvider(ABC):
    """Unified interface for local vLLM, commercial APIs, and deterministic simulation judges."""

    def __init__(self, profile: JudgeProfile) -> None:
        self.profile = profile

    @property
    def name(self) -> str:
        return self.profile.name

    @property
    def model_family(self) -> str:
        return self.profile.model_family

    @abstractmethod
    async def judge_pointwise(
        self,
        prompt: str,
        response: str,
        *,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        candidate_family: str = "unknown",
        few_shot_examples: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        call_index: int = 0,
    ) -> PointwiseJudgment:
        """Score a single candidate response on a 1-5 scale with confidence and cost."""

    @abstractmethod
    async def judge_pairwise(
        self,
        prompt: str,
        response_first: str,
        response_second: str,
        *,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        family_first: str = "unknown",
        family_second: str = "unknown",
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        call_index: int = 0,
    ) -> PairwiseJudgment:
        """Compare two candidate responses (first vs second) and return winner ('A'/'B'/'tie')."""

    @abstractmethod
    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Generate structured JSON (used for automated Rubric generation & prompt optimization)."""
