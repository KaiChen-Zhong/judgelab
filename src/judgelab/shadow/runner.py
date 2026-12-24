"""Shadow Mode (Canary) Runner comparing Production Judge vs Candidate Shadow Judge on live/replay traffic."""

from __future__ import annotations

import asyncio
import uuid
from typing import Literal, Sequence

import numpy as np

from judgelab.metrics.agreement import cohen_kappa
from judgelab.models import (
    GoldenSample,
    HITLItem,
    PointwiseJudgment,
    RubricSpec,
    ShadowReport,
)
from judgelab.providers.base import BaseJudgeProvider
from judgelab.runtime.executor import BatchExecutor
from judgelab.storage import JudgeLabStorage


class ShadowModeRunner:
    """
    Runs Production Judge and Candidate Shadow Judge in parallel on production/replay traffic
    without impacting live CI gate verdicts. Quantifies Gate Flip Impact, P95 latency delta,
    cost delta, routes high-disagreement cases to HITL, and emits a promotion recommendation.
    """

    def __init__(
        self,
        production_judge: BaseJudgeProvider,
        shadow_judge: BaseJudgeProvider,
        *,
        pass_threshold: int = 4,
        max_gate_flip_rate: float = 0.08,
        min_prod_shadow_kappa: float = 0.72,
        max_p95_latency_ratio: float = 2.0,
        max_concurrency: int = 16,
        storage: JudgeLabStorage | None = None,
    ) -> None:
        self.prod = production_judge
        self.shadow = shadow_judge
        self.pass_threshold = pass_threshold
        self.max_gate_flip_rate = max_gate_flip_rate
        self.min_prod_shadow_kappa = min_prod_shadow_kappa
        self.max_p95_latency_ratio = max_p95_latency_ratio
        self.max_concurrency = max_concurrency
        self.storage = storage

    async def run(
        self,
        samples: Sequence[GoldenSample],
        *,
        prod_rubric: RubricSpec | None = None,
        shadow_rubric: RubricSpec | None = None,
        enqueue_disagreements_to_hitl: bool = True,
    ) -> ShadowReport:
        executor = BatchExecutor(max_concurrency=self.max_concurrency)

        async def _run_pair(
            s: GoldenSample,
        ) -> tuple[GoldenSample, PointwiseJudgment, PointwiseJudgment]:
            meta = {
                "true_score": s.human_score_a,
                "annotator_scores": s.human_annotator_scores,
                "difficulty": s.difficulty,
            }
            p_j, s_j = await asyncio.gather(
                self.prod.judge_pointwise(
                    s.prompt,
                    s.response_a,
                    rubric=prod_rubric,
                    sample_id=s.sample_id,
                    candidate_family=s.model_family_a,
                    metadata=meta,
                ),
                self.shadow.judge_pointwise(
                    s.prompt,
                    s.response_a,
                    rubric=shadow_rubric or prod_rubric,
                    sample_id=s.sample_id,
                    candidate_family=s.model_family_a,
                    metadata=meta,
                ),
            )
            return s, p_j, s_j

        raw, _ = await executor.map_concurrent(
            samples,
            _run_pair,
            id_fn=lambda s: s.sample_id,
            judge_name=f"shadow({self.prod.name}->{self.shadow.name})",
        )
        valid = [r for r in raw if r is not None]
        if not valid:
            raise RuntimeError("No valid shadow comparisons completed.")

        p_scores = [p.score for _, p, _ in valid]
        s_scores = [sh.score for _, _, sh in valid]
        n = len(valid)

        exact = sum(1 for a, b in zip(p_scores, s_scores) if a == b) / n
        within1 = sum(1 for a, b in zip(p_scores, s_scores) if abs(a - b) <= 1) / n
        kappa = cohen_kappa(p_scores, s_scores, weights="quadratic")

        pass_to_fail = 0
        fail_to_pass = 0
        routed_hitl = 0
        for sample, pj, sj in valid:
            p_pass = pj.score >= self.pass_threshold
            s_pass = sj.score >= self.pass_threshold
            flipped = p_pass != s_pass
            if p_pass and not s_pass:
                pass_to_fail += 1
            elif not p_pass and s_pass:
                fail_to_pass += 1

            if enqueue_disagreements_to_hitl and self.storage is not None and (abs(pj.score - sj.score) >= 2 or flipped):
                if routed_hitl < 25:  # Cap per-run HITL flood protection
                    await self.storage.enqueue_hitl(
                        HITLItem(
                            item_id=f"SHDW-{uuid.uuid4().hex[:8]}",
                            sample_id=sample.sample_id,
                            domain=sample.domain,
                            prompt=sample.prompt,
                            response_a=sample.response_a,
                            tier1_score=pj.score,
                            tier1_confidence=pj.confidence,
                            tier2_score=sj.score,
                            tier2_confidence=sj.confidence,
                            escalation_reason=f"shadow_gate_flip ({self.prod.name}={pj.score} vs {self.shadow.name}={sj.score})",
                        )
                    )
                    routed_hitl += 1

        gate_flips = pass_to_fail + fail_to_pass
        gate_flip_rate = gate_flips / n
        p_p95 = float(np.percentile([p.latency_ms for _, p, _ in valid], 95))
        s_p95 = float(np.percentile([sh.latency_ms for _, _, sh in valid], 95))
        p_cost = sum(p.cost_usd for _, p, _ in valid)
        s_cost = sum(sh.cost_usd for _, _, sh in valid)
        cost_delta_pct = ((s_cost - p_cost) / p_cost * 100.0) if p_cost > 0 else 0.0

        reasons: list[str] = []
        recommendation: Literal["PROMOTE", "HOLD_FOR_REVIEW", "REJECT"] = "PROMOTE"

        if kappa < self.min_prod_shadow_kappa:
            reasons.append(f"Prod-vs-Shadow κ={kappa:.4f} < {self.min_prod_shadow_kappa:.2f}.")
            recommendation = "REJECT"
        if gate_flip_rate > self.max_gate_flip_rate:
            reasons.append(
                f"CI Gate flip rate {gate_flip_rate:.2%} > {self.max_gate_flip_rate:.2%} "
                f"(pass->fail={pass_to_fail}, fail->pass={fail_to_pass})."
            )
            if recommendation != "REJECT":
                recommendation = "HOLD_FOR_REVIEW"
        if p_p95 > 0 and (s_p95 / p_p95) > self.max_p95_latency_ratio:
            reasons.append(f"Shadow P95 latency ({s_p95:.1f}ms) > {self.max_p95_latency_ratio}x prod ({p_p95:.1f}ms).")
            if recommendation == "PROMOTE":
                recommendation = "HOLD_FOR_REVIEW"
        if not reasons:
            reasons.append(
                f"Shadow judge aligned with production (κ={kappa:.4f}, flip_rate={gate_flip_rate:.2%}); safe for canary promotion."
            )

        report = ShadowReport(
            production_judge=self.prod.name,
            shadow_judge=self.shadow.name,
            n_samples=n,
            exact_agreement_rate=round(exact, 4),
            within_1_agreement_rate=round(within1, 4),
            prod_shadow_kappa_quadratic=round(kappa, 4),
            pass_threshold=self.pass_threshold,
            gate_flip_count=gate_flips,
            gate_flip_rate=round(gate_flip_rate, 4),
            pass_to_fail_count=pass_to_fail,
            fail_to_pass_count=fail_to_pass,
            prod_p95_latency_ms=round(p_p95, 2),
            shadow_p95_latency_ms=round(s_p95, 2),
            prod_cost_usd=round(p_cost, 6),
            shadow_cost_usd=round(s_cost, 6),
            cost_delta_pct=round(cost_delta_pct, 2),
            routed_to_hitl_count=routed_hitl,
            recommendation=recommendation,
            reasons=reasons,
        )
        if self.storage is not None:
            await self.storage.save_shadow_report(report)
        return report
