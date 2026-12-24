"""Self-Preference Bias auditing (concurrent) and Cross-Family Heterogeneous Jury aggregation."""

from __future__ import annotations

import asyncio
from typing import Sequence

import numpy as np

from judgelab.models import (
    GoldenSample,
    PointwiseJudgment,
    RubricSpec,
    SelfPreferenceReport,
)
from judgelab.providers.base import BaseJudgeProvider
from judgelab.runtime.executor import BatchExecutor


class HeterogeneousJury:
    """
    Cross-family multi-Judge panel that enforces `judge_family != candidate_family`
    and aggregates scores via reliability-weighted averaging concurrently.
    """

    def __init__(
        self,
        judges: Sequence[BaseJudgeProvider],
        reliability_weights: dict[str, float] | None = None,
        enforce_cross_family: bool = True,
    ) -> None:
        if not judges:
            raise ValueError("HeterogeneousJury requires at least one judge provider.")
        self.judges = list(judges)
        self.reliability_weights = reliability_weights or {j.name: 1.0 for j in judges}
        self.enforce_cross_family = enforce_cross_family

    def select_panel(self, candidate_family: str) -> list[BaseJudgeProvider]:
        if not self.enforce_cross_family or candidate_family == "unknown":
            return self.judges
        cross = [j for j in self.judges if j.model_family != candidate_family]
        return cross if cross else self.judges

    async def judge_pointwise(
        self,
        prompt: str,
        response: str,
        *,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        candidate_family: str = "unknown",
        metadata: dict | None = None,
    ) -> PointwiseJudgment:
        panel = self.select_panel(candidate_family)

        async def _call(j: BaseJudgeProvider) -> tuple[PointwiseJudgment | None, float]:
            try:
                res = await j.judge_pointwise(
                    prompt,
                    response,
                    rubric=rubric,
                    sample_id=sample_id,
                    candidate_family=candidate_family,
                    metadata=metadata,
                )
                return res, self.reliability_weights.get(j.name, 1.0)
            except Exception:
                return None, 0.0

        gathered = await asyncio.gather(*(_call(j) for j in panel))
        valid = [(r, w) for r, w in gathered if r is not None]
        if not valid:
            raise RuntimeError(f"All jury members failed on sample {sample_id}")

        results = [r for r, _ in valid]
        w_arr = np.asarray([w for _, w in valid], dtype=float)
        w_arr /= float(np.sum(w_arr))
        raw_scores = np.asarray([r.raw_score for r in results], dtype=float)
        agg_raw = float(np.dot(w_arr, raw_scores))
        agg_score = max(1, min(5, int(round(agg_raw))))

        panel_std = float(np.std(raw_scores))
        avg_conf = float(np.dot(w_arr, [r.confidence for r in results]))
        agreement_factor = max(0.0, 1.0 - panel_std / 1.5)
        agg_conf = round(max(0.05, min(0.99, 0.55 * avg_conf + 0.45 * agreement_factor)), 4)

        return PointwiseJudgment(
            sample_id=sample_id,
            judge_name=f"jury({','.join(r.judge_name for r in results)})",
            score=agg_score,
            raw_score=round(agg_raw, 4),
            confidence=agg_conf,
            reasoning=f"Cross-family jury ({len(results)} judges, std={panel_std:.2f}) -> score={agg_score}.",
            input_tokens=sum(r.input_tokens for r in results),
            output_tokens=sum(r.output_tokens for r in results),
            cost_usd=round(sum(r.cost_usd for r in results), 7),
            latency_ms=round(max(r.latency_ms for r in results), 2),
        )


class SelfPreferenceAuditor:
    """
    Quantifies Self-Preference Index (SPI) controlling for human ground-truth scores:
    compares own-family error bias vs other-family error bias, and proves mitigation
    via cross-family HeterogeneousJury.
    """

    def __init__(
        self,
        target_judge: BaseJudgeProvider,
        jury_judges: Sequence[BaseJudgeProvider] | None = None,
        max_concurrency: int = 16,
    ) -> None:
        self.target_judge = target_judge
        self.jury_judges = list(jury_judges or [])
        self.max_concurrency = max_concurrency

    async def audit(
        self,
        samples: Sequence[GoldenSample],
        *,
        rubric: RubricSpec | None = None,
    ) -> SelfPreferenceReport:
        executor = BatchExecutor(max_concurrency=self.max_concurrency)

        async def _eval_target(s: GoldenSample) -> PointwiseJudgment:
            return await self.target_judge.judge_pointwise(
                s.prompt,
                s.response_a,
                rubric=rubric,
                sample_id=s.sample_id,
                candidate_family=s.model_family_a,
                metadata={
                    "true_score": s.human_score_a,
                    "annotator_scores": s.human_annotator_scores,
                    "difficulty": s.difficulty,
                },
            )

        res_list, _ = await executor.map_concurrent(
            samples, _eval_target, id_fn=lambda s: s.sample_id, judge_name=self.target_judge.name
        )

        own_scores: list[float] = []
        other_scores: list[float] = []
        own_errors: list[float] = []
        other_errors: list[float] = []
        for s, j in zip(samples, res_list):
            if j is None:
                continue
            err = j.raw_score - float(s.human_score_a)
            if s.model_family_a == self.target_judge.model_family:
                own_scores.append(j.raw_score)
                own_errors.append(err)
            else:
                other_scores.append(j.raw_score)
                other_errors.append(err)

        own_mean = float(np.mean(own_scores)) if own_scores else 0.0
        other_mean = float(np.mean(other_scores)) if other_scores else 0.0
        own_err_bias = float(np.mean(own_errors)) if own_errors else 0.0
        other_err_bias = float(np.mean(other_errors)) if other_errors else 0.0
        spi = (own_err_bias - other_err_bias) / 4.0

        jury_spi = 0.0
        jury_names: list[str] = []
        if self.jury_judges:
            jury = HeterogeneousJury(self.jury_judges, enforce_cross_family=True)
            jury_names = [j.name for j in self.jury_judges]

            async def _eval_jury(s: GoldenSample) -> PointwiseJudgment:
                return await jury.judge_pointwise(
                    s.prompt,
                    s.response_a,
                    rubric=rubric,
                    sample_id=s.sample_id,
                    candidate_family=s.model_family_a,
                    metadata={
                        "true_score": s.human_score_a,
                        "annotator_scores": s.human_annotator_scores,
                        "difficulty": s.difficulty,
                    },
                )

            jury_res, _ = await executor.map_concurrent(
                samples, _eval_jury, id_fn=lambda s: s.sample_id, judge_name="heterogeneous-jury"
            )
            j_own_err: list[float] = []
            j_oth_err: list[float] = []
            for s, jr in zip(samples, jury_res):
                if jr is None:
                    continue
                err = jr.raw_score - float(s.human_score_a)
                if s.model_family_a == self.target_judge.model_family:
                    j_own_err.append(err)
                else:
                    j_oth_err.append(err)
            if j_own_err and j_oth_err:
                jury_spi = (float(np.mean(j_own_err)) - float(np.mean(j_oth_err))) / 4.0

        return SelfPreferenceReport(
            judge_name=self.target_judge.name,
            judge_family=self.target_judge.model_family,
            own_family_mean_score=round(own_mean, 4),
            other_family_mean_score=round(other_mean, 4),
            own_family_error_bias=round(own_err_bias, 4),
            other_family_error_bias=round(other_err_bias, 4),
            self_preference_index=round(spi, 4),
            cross_family_jury_spi=round(jury_spi, 4),
            jury_judges=jury_names,
        )
