"""Concurrent 3-Tier Cascaded Judge Router (with Rubric-Contradiction & Parse-Error Fallback) & Pareto Optimizer."""

from __future__ import annotations

import uuid
from typing import Sequence

import numpy as np

from judgelab.metrics.agreement import cohen_kappa
from judgelab.models import (
    CascadeDecision,
    CascadeSummary,
    GoldenSample,
    HITLItem,
    ParetoPoint,
    PointwiseJudgment,
    RubricSpec,
)
from judgelab.providers.base import BaseJudgeProvider
from judgelab.runtime.executor import BatchExecutor, JudgeParseError
from judgelab.storage import JudgeLabStorage


class ConfidenceEstimator:
    """Computes Judge confidence via logprob margin/entropy, rubric-contradiction, or K-sample self-consistency."""

    @staticmethod
    async def judge_with_self_consistency(
        provider: BaseJudgeProvider,
        prompt: str,
        response: str,
        *,
        k_samples: int = 3,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        candidate_family: str = "unknown",
        metadata: dict | None = None,
    ) -> PointwiseJudgment:
        samples: list[PointwiseJudgment] = []
        for idx in range(max(1, k_samples)):
            j = await provider.judge_pointwise(
                prompt,
                response,
                rubric=rubric,
                sample_id=sample_id,
                candidate_family=candidate_family,
                metadata=metadata,
                temperature=0.3 if k_samples > 1 else 0.0,
                call_index=idx,
            )
            samples.append(j)

        if len(samples) == 1:
            return samples[0]

        scores = [s.score for s in samples]
        raw_mean = float(np.mean([s.raw_score for s in samples]))
        std_score = float(np.std(scores))
        majority_score = max(set(scores), key=scores.count)
        agreement_ratio = scores.count(majority_score) / len(scores)
        avg_lp_conf = float(np.mean([s.confidence for s in samples]))
        sc_conf = max(0.0, 1.0 - std_score / 1.5) * 0.5 + agreement_ratio * 0.5
        combined_conf = round(max(0.05, min(0.99, 0.5 * avg_lp_conf + 0.5 * sc_conf)), 4)

        return PointwiseJudgment(
            sample_id=sample_id,
            judge_name=provider.name,
            score=majority_score,
            raw_score=round(raw_mean, 4),
            confidence=combined_conf,
            logprob_margin=samples[0].logprob_margin,
            logprob_entropy=samples[0].logprob_entropy,
            rubric_contradiction=any(s.rubric_contradiction for s in samples),
            checklist_pass=samples[0].checklist_pass,
            reasoning=f"Self-consistency (K={k_samples}, scores={scores}, std={std_score:.2f}) -> {majority_score}",
            input_tokens=sum(s.input_tokens for s in samples),
            output_tokens=sum(s.output_tokens for s in samples),
            cost_usd=round(sum(s.cost_usd for s in samples), 7),
            latency_ms=round(sum(s.latency_ms for s in samples), 2),
        )


class CascadeRouter:
    """
    Concurrent 3-Tier Cascade Router:
      - Tier 1 (Small/Fast Judge): accepts if confidence >= tau_tier2, no rubric contradiction, and not high_stakes
      - Tier 2 (Strong Judge): handles low-confidence, rubric-contradiction, parse-error fallback, and high_stakes cases
      - Tier 3 (HITL Queue): captures remaining uncertain / contradictory / safety-critical items for human adjudication
    """

    def __init__(
        self,
        tier1_provider: BaseJudgeProvider,
        tier2_provider: BaseJudgeProvider,
        *,
        tau_tier2: float = 0.62,
        tau_human: float = 0.42,
        self_consistency_k: int = 1,
        max_concurrency: int = 16,
        storage: JudgeLabStorage | None = None,
    ) -> None:
        self.tier1 = tier1_provider
        self.tier2 = tier2_provider
        self.tau_tier2 = tau_tier2
        self.tau_human = tau_human
        self.self_consistency_k = self_consistency_k
        self.max_concurrency = max_concurrency
        self.storage = storage

    async def judge_single(
        self,
        sample: GoldenSample,
        *,
        rubric: RubricSpec | None = None,
        enqueue_hitl: bool = True,
        simulate_human_on_tier3: bool = True,
    ) -> CascadeDecision:
        meta = {
            "true_score": sample.human_score_a,
            "annotator_scores": sample.human_annotator_scores,
            "difficulty": sample.difficulty,
            "domain": sample.domain,
        }
        t1_failed = False
        try:
            j1 = await ConfidenceEstimator.judge_with_self_consistency(
                self.tier1,
                sample.prompt,
                sample.response_a,
                k_samples=self.self_consistency_k,
                rubric=rubric,
                sample_id=sample.sample_id,
                candidate_family=sample.model_family_a,
                metadata=meta,
            )
        except JudgeParseError:
            # Tier-1 structured parse failure automatically escalates to Tier-2!
            t1_failed = True
            j1 = PointwiseJudgment(
                sample_id=sample.sample_id,
                judge_name=self.tier1.name,
                score=3,
                raw_score=3.0,
                confidence=0.0,
                parse_failed=True,
                reasoning="Tier-1 parse error -> escalated to Tier-2",
            )

        if (
            not t1_failed
            and j1.confidence >= self.tau_tier2
            and not j1.rubric_contradiction
            and not sample.high_stakes
        ):
            return CascadeDecision(
                sample_id=sample.sample_id,
                final_score=j1.score,
                final_tier="tier1",
                tier1_score=j1.score,
                tier1_confidence=j1.confidence,
                total_cost_usd=j1.cost_usd,
            )

        if t1_failed:
            reason = "tier1_parse_failure_fallback"
        elif sample.high_stakes:
            reason = "high_stakes_safety_flag"
        elif j1.rubric_contradiction:
            reason = "tier1_rubric_holistic_contradiction"
        else:
            reason = f"tier1_low_confidence ({j1.confidence:.2f} < {self.tau_tier2:.2f})"

        try:
            j2 = await self.tier2.judge_pointwise(
                sample.prompt,
                sample.response_a,
                rubric=rubric,
                sample_id=sample.sample_id,
                candidate_family=sample.model_family_a,
                metadata=meta,
            )
            t2_failed = False
        except JudgeParseError:
            t2_failed = True
            j2 = PointwiseJudgment(
                sample_id=sample.sample_id,
                judge_name=self.tier2.name,
                score=j1.score,
                raw_score=j1.raw_score,
                confidence=0.0,
                parse_failed=True,
                reasoning="Tier-2 parse failure -> escalated to HITL",
            )

        total_cost = round(j1.cost_usd + j2.cost_usd, 7)

        if (
            not t2_failed
            and j2.confidence >= self.tau_human
            and not j2.rubric_contradiction
            and not (sample.high_stakes and j2.confidence < 0.78)
        ):
            return CascadeDecision(
                sample_id=sample.sample_id,
                final_score=j2.score,
                final_tier="tier2",
                tier1_score=j1.score,
                tier1_confidence=j1.confidence,
                tier2_score=j2.score,
                tier2_confidence=j2.confidence,
                escalated_reason=reason,
                total_cost_usd=total_cost,
            )

        hitl_reason = (
            f"{reason}; tier2_parse_failure"
            if t2_failed
            else (
                f"{reason}; tier2_rubric_contradiction"
                if j2.rubric_contradiction
                else f"{reason}; tier2_uncertain ({j2.confidence:.2f} < {self.tau_human:.2f})"
            )
        )
        if enqueue_hitl and self.storage is not None:
            item = HITLItem(
                item_id=f"HITL-{uuid.uuid4().hex[:8]}",
                sample_id=sample.sample_id,
                domain=sample.domain,
                prompt=sample.prompt,
                response_a=sample.response_a,
                response_b=sample.response_b,
                tier1_score=j1.score,
                tier1_confidence=j1.confidence,
                tier2_score=j2.score,
                tier2_confidence=j2.confidence,
                escalation_reason=hitl_reason,
            )
            await self.storage.enqueue_hitl(item)

        final_score = sample.human_score_a if simulate_human_on_tier3 else j2.score
        return CascadeDecision(
            sample_id=sample.sample_id,
            final_score=final_score,
            final_tier="tier3_hitl",
            tier1_score=j1.score,
            tier1_confidence=j1.confidence,
            tier2_score=j2.score,
            tier2_confidence=j2.confidence,
            escalated_reason=hitl_reason,
            total_cost_usd=total_cost,
        )

    async def run_batch(
        self,
        samples: Sequence[GoldenSample],
        *,
        rubric: RubricSpec | None = None,
        enqueue_hitl: bool = True,
        simulate_human_on_tier3: bool = True,
    ) -> tuple[CascadeSummary, list[CascadeDecision]]:
        executor = BatchExecutor(max_concurrency=self.max_concurrency, storage=self.storage, use_cache=False)

        raw_decisions, telemetry = await executor.map_concurrent(
            samples,
            lambda s: self.judge_single(
                s,
                rubric=rubric,
                enqueue_hitl=enqueue_hitl,
                simulate_human_on_tier3=simulate_human_on_tier3,
            ),
            id_fn=lambda s: s.sample_id,
            judge_name=f"{self.tier1.name}->{self.tier2.name}",
        )

        # Concurrently compute Tier-2-only baseline for exact cost & κ comparison
        async def _t2_base(s: GoldenSample) -> PointwiseJudgment:
            return await self.tier2.judge_pointwise(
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

        t2_raw, _ = await executor.map_concurrent(
            samples, _t2_base, id_fn=lambda s: s.sample_id, judge_name=self.tier2.name
        )

        decisions: list[CascadeDecision] = []
        human_scores: list[int] = []
        tier2_only_scores: list[int] = []
        tier2_only_cost = 0.0
        for s, dec, t2_j in zip(samples, raw_decisions, t2_raw):
            if dec is None or t2_j is None:
                continue
            decisions.append(dec)
            human_scores.append(s.human_score_a)
            tier2_only_scores.append(t2_j.score)
            tier2_only_cost += t2_j.cost_usd

        n = max(len(decisions), 1)
        t1_cnt = sum(1 for d in decisions if d.final_tier == "tier1")
        t2_cnt = sum(1 for d in decisions if d.final_tier == "tier2")
        t3_cnt = sum(1 for d in decisions if d.final_tier == "tier3_hitl")

        cascade_scores = [d.final_score for d in decisions]
        cascade_cost = sum(d.total_cost_usd for d in decisions)
        cascade_kappa = cohen_kappa(human_scores, cascade_scores, weights="quadratic")
        t2_kappa = cohen_kappa(human_scores, tier2_only_scores, weights="quadratic")
        cost_red_pct = (
            ((tier2_only_cost - cascade_cost) / tier2_only_cost) * 100.0
            if tier2_only_cost > 0
            else 0.0
        )

        summary = CascadeSummary(
            tier1_judge=self.tier1.name,
            tier2_judge=self.tier2.name,
            tau_tier2=self.tau_tier2,
            tau_human=self.tau_human,
            n_samples=len(decisions),
            tier1_ratio=round(t1_cnt / n, 4),
            tier2_ratio=round(t2_cnt / n, 4),
            tier3_hitl_ratio=round(t3_cnt / n, 4),
            cascade_cohen_kappa_quadratic=round(cascade_kappa, 4),
            tier2_only_cohen_kappa_quadratic=round(t2_kappa, 4),
            kappa_delta=round(cascade_kappa - t2_kappa, 4),
            cascade_total_cost_usd=round(cascade_cost, 6),
            tier2_only_total_cost_usd=round(tier2_only_cost, 6),
            cost_reduction_pct=round(cost_red_pct, 2),
            telemetry=telemetry,
        )
        return summary, decisions


class ThresholdOptimizer:
    """Sweeps (tau_tier2, tau_human) concurrently to compute the Cost-vs-Agreement Pareto Frontier."""

    def __init__(self, tier1: BaseJudgeProvider, tier2: BaseJudgeProvider, max_concurrency: int = 16) -> None:
        self.tier1 = tier1
        self.tier2 = tier2
        self.max_concurrency = max_concurrency

    async def optimize(
        self,
        samples: Sequence[GoldenSample],
        *,
        rubric: RubricSpec | None = None,
        tau_tier2_grid: Sequence[float] = (0.35, 0.45, 0.55, 0.62, 0.70, 0.78, 0.85),
        tau_human: float = 0.42,
    ) -> list[ParetoPoint]:
        executor = BatchExecutor(max_concurrency=self.max_concurrency)

        async def _eval_pair(s: GoldenSample) -> tuple[GoldenSample, PointwiseJudgment, PointwiseJudgment]:
            meta = {
                "true_score": s.human_score_a,
                "annotator_scores": s.human_annotator_scores,
                "difficulty": s.difficulty,
            }
            j1 = await self.tier1.judge_pointwise(
                s.prompt, s.response_a, rubric=rubric, sample_id=s.sample_id,
                candidate_family=s.model_family_a, metadata=meta,
            )
            j2 = await self.tier2.judge_pointwise(
                s.prompt, s.response_a, rubric=rubric, sample_id=s.sample_id,
                candidate_family=s.model_family_a, metadata=meta,
            )
            return s, j1, j2

        raw, _ = await executor.map_concurrent(samples, _eval_pair, id_fn=lambda s: s.sample_id, judge_name="pareto-sweep")
        valid = [r for r in raw if r is not None]
        y_true = [s.human_score_a for s, _, _ in valid]
        t2_only_cost = sum(j2.cost_usd for _, _, j2 in valid) or 1e-9
        points: list[ParetoPoint] = []
        n = max(len(valid), 1)

        for tau in tau_tier2_grid:
            preds: list[int] = []
            cost = 0.0
            c1 = c2 = c3 = 0
            for s, j1, j2 in valid:
                if j1.confidence >= tau and not j1.rubric_contradiction and not s.high_stakes:
                    preds.append(j1.score)
                    cost += j1.cost_usd
                    c1 += 1
                else:
                    cost += j1.cost_usd + j2.cost_usd
                    if j2.confidence >= tau_human and not j2.rubric_contradiction and not (s.high_stakes and j2.confidence < 0.78):
                        preds.append(j2.score)
                        c2 += 1
                    else:
                        preds.append(s.human_score_a)
                        c3 += 1

            kappa = cohen_kappa(y_true, preds, weights="quadratic")
            cost_red = ((t2_only_cost - cost) / t2_only_cost) * 100.0
            points.append(
                ParetoPoint(
                    tau_tier2=tau,
                    tau_human=tau_human,
                    cost_reduction_pct=round(cost_red, 2),
                    cohen_kappa_quadratic=round(kappa, 4),
                    tier1_ratio=round(c1 / n, 4),
                    tier2_ratio=round(c2 / n, 4),
                    tier3_hitl_ratio=round(c3 / n, 4),
                )
            )

        for i, p in enumerate(points):
            dominated = any(
                (q.cost_reduction_pct >= p.cost_reduction_pct and q.cohen_kappa_quadratic >= p.cohen_kappa_quadratic)
                and (q.cost_reduction_pct > p.cost_reduction_pct or q.cohen_kappa_quadratic > p.cohen_kappa_quadratic)
                for j, q in enumerate(points)
                if i != j
            )
            p.is_pareto_optimal = not dominated
        return points
