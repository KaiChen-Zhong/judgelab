"""3-Tier Cascaded Judge Router, Confidence Estimation, and Pareto Threshold Optimizer."""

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
from judgelab.storage import JudgeLabStorage


class ConfidenceEstimator:
    """Computes Judge confidence via logprob margin/entropy or K-sample self-consistency."""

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
        """Sample K times (temperature=0.3) and combine variance + logprob into unified confidence."""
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
            checklist_pass=samples[0].checklist_pass,
            reasoning=f"Self-consistency (K={k_samples}, scores={scores}, std={std_score:.2f}) -> {majority_score}",
            input_tokens=sum(s.input_tokens for s in samples),
            output_tokens=sum(s.output_tokens for s in samples),
            cost_usd=round(sum(s.cost_usd for s in samples), 7),
            latency_ms=round(sum(s.latency_ms for s in samples), 2),
        )


class CascadeRouter:
    """
    Routes evaluations through 3 tiers:
      - Tier 1 (Small/Fast Judge): accepts if confidence >= tau_tier2 and not high_stakes
      - Tier 2 (Strong Judge): handles escalated uncertain cases; accepts if confidence >= tau_human
      - Tier 3 (HITL Queue): captures remaining low-confidence / high-stakes items for human review
    """

    def __init__(
        self,
        tier1_provider: BaseJudgeProvider,
        tier2_provider: BaseJudgeProvider,
        *,
        tau_tier2: float = 0.62,
        tau_human: float = 0.42,
        self_consistency_k: int = 1,
        storage: JudgeLabStorage | None = None,
    ) -> None:
        self.tier1 = tier1_provider
        self.tier2 = tier2_provider
        self.tau_tier2 = tau_tier2
        self.tau_human = tau_human
        self.self_consistency_k = self_consistency_k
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
            "difficulty": sample.difficulty,
            "domain": sample.domain,
        }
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

        # Tier-1 fast path
        if j1.confidence >= self.tau_tier2 and not sample.high_stakes:
            return CascadeDecision(
                sample_id=sample.sample_id,
                final_score=j1.score,
                final_tier="tier1",
                tier1_score=j1.score,
                tier1_confidence=j1.confidence,
                total_cost_usd=j1.cost_usd,
            )

        reason = (
            "high_stakes_safety_flag"
            if sample.high_stakes
            else f"tier1_low_confidence ({j1.confidence:.2f} < {self.tau_tier2:.2f})"
        )
        j2 = await self.tier2.judge_pointwise(
            sample.prompt,
            sample.response_a,
            rubric=rubric,
            sample_id=sample.sample_id,
            candidate_family=sample.model_family_a,
            metadata=meta,
        )
        total_cost = round(j1.cost_usd + j2.cost_usd, 7)

        # Tier-2 accepted
        if j2.confidence >= self.tau_human and not (sample.high_stakes and j2.confidence < 0.75):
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

        # Tier-3 HITL escalation
        hitl_reason = (
            f"{reason}; tier2_uncertain ({j2.confidence:.2f} < {self.tau_human:.2f})"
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
        decisions: list[CascadeDecision] = []
        tier2_only_scores: list[int] = []
        tier2_only_cost = 0.0
        human_scores: list[int] = []

        for s in samples:
            dec = await self.judge_single(
                s,
                rubric=rubric,
                enqueue_hitl=enqueue_hitl,
                simulate_human_on_tier3=simulate_human_on_tier3,
            )
            decisions.append(dec)
            human_scores.append(s.human_score_a)

            # Compute Tier-2-only baseline for exact cost & κ comparison
            t2_base = await self.tier2.judge_pointwise(
                s.prompt,
                s.response_a,
                rubric=rubric,
                sample_id=s.sample_id,
                candidate_family=s.model_family_a,
                metadata={"true_score": s.human_score_a, "difficulty": s.difficulty},
            )
            tier2_only_scores.append(t2_base.score)
            tier2_only_cost += t2_base.cost_usd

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
        )
        return summary, decisions


class ThresholdOptimizer:
    """Sweeps (tau_tier2, tau_human) on calibration data to produce the Cost-vs-Agreement Pareto Frontier."""

    def __init__(self, tier1: BaseJudgeProvider, tier2: BaseJudgeProvider) -> None:
        self.tier1 = tier1
        self.tier2 = tier2

    async def optimize(
        self,
        samples: Sequence[GoldenSample],
        *,
        rubric: RubricSpec | None = None,
        tau_tier2_grid: Sequence[float] = (0.35, 0.45, 0.55, 0.62, 0.70, 0.78, 0.85),
        tau_human: float = 0.40,
    ) -> list[ParetoPoint]:
        # Precompute Tier-1 and Tier-2 judgments once for fast grid search
        t1_list: list[PointwiseJudgment] = []
        t2_list: list[PointwiseJudgment] = []
        y_true: list[int] = []
        for s in samples:
            meta = {"true_score": s.human_score_a, "difficulty": s.difficulty}
            t1_list.append(
                await self.tier1.judge_pointwise(
                    s.prompt, s.response_a, rubric=rubric, sample_id=s.sample_id,
                    candidate_family=s.model_family_a, metadata=meta,
                )
            )
            t2_list.append(
                await self.tier2.judge_pointwise(
                    s.prompt, s.response_a, rubric=rubric, sample_id=s.sample_id,
                    candidate_family=s.model_family_a, metadata=meta,
                )
            )
            y_true.append(s.human_score_a)

        t2_only_cost = sum(j.cost_usd for j in t2_list) or 1e-9
        points: list[ParetoPoint] = []
        n = max(len(samples), 1)

        for tau in tau_tier2_grid:
            preds: list[int] = []
            cost = 0.0
            c1 = c2 = c3 = 0
            for s, j1, j2 in zip(samples, t1_list, t2_list):
                if j1.confidence >= tau and not s.high_stakes:
                    preds.append(j1.score)
                    cost += j1.cost_usd
                    c1 += 1
                else:
                    cost += j1.cost_usd + j2.cost_usd
                    if j2.confidence >= tau_human and not (s.high_stakes and j2.confidence < 0.75):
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

        # Mark Pareto-optimal points (maximize both cost_reduction_pct and cohen_kappa_quadratic)
        for i, p in enumerate(points):
            dominated = any(
                (q.cost_reduction_pct >= p.cost_reduction_pct and q.cohen_kappa_quadratic >= p.cohen_kappa_quadratic)
                and (q.cost_reduction_pct > p.cost_reduction_pct or q.cohen_kappa_quadratic > p.cohen_kappa_quadratic)
                for j, q in enumerate(points)
                if i != j
            )
            p.is_pareto_optimal = not dominated
        return points
