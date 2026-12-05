"""Position Bias detection (dual-order Pairwise + McNemar test) and mitigation."""

from __future__ import annotations

from typing import Literal, Sequence

from scipy import stats

from judgelab.models import (
    GoldenSample,
    PairwiseJudgment,
    PositionBiasReport,
    RubricSpec,
)
from judgelab.providers.base import BaseJudgeProvider


def _invert_winner(w: Literal["A", "B", "tie"]) -> Literal["A", "B", "tie"]:
    if w == "A":
        return "B"
    if w == "B":
        return "A"
    return "tie"


class PositionBiasAuditor:
    """
    Audits and mitigates position bias via Dual-Order Pairwise Evaluation:
    evaluates both (A, B) and (B, A) and resolves order conflicts.
    """

    def __init__(
        self,
        provider: BaseJudgeProvider,
        escalation_provider: BaseJudgeProvider | None = None,
    ) -> None:
        self.provider = provider
        self.escalation_provider = escalation_provider

    async def evaluate_dual_order(
        self,
        sample: GoldenSample,
        *,
        rubric: RubricSpec | None = None,
        strategy: Literal["tie", "confidence_weighted", "escalate"] = "escalate",
    ) -> PairwiseJudgment:
        """Evaluate (A, B) and (B, A) and return a position-debiased PairwiseJudgment."""
        fwd = await self.provider.judge_pairwise(
            sample.prompt,
            sample.response_a,
            sample.response_b,
            rubric=rubric,
            sample_id=sample.sample_id,
            family_first=sample.model_family_a,
            family_second=sample.model_family_b,
            metadata={
                "true_score_first": sample.human_score_a,
                "true_score_second": sample.human_score_b or sample.human_score_a,
            },
            call_index=0,
        )
        rev_raw = await self.provider.judge_pairwise(
            sample.prompt,
            sample.response_b,
            sample.response_a,
            rubric=rubric,
            sample_id=sample.sample_id,
            family_first=sample.model_family_b,
            family_second=sample.model_family_a,
            metadata={
                "true_score_first": sample.human_score_b or sample.human_score_a,
                "true_score_second": sample.human_score_a,
            },
            call_index=1,
        )
        # Map reverse result back to original (A, B) coordinates
        rev_mapped = _invert_winner(rev_raw.winner)
        consistent = fwd.winner == rev_mapped
        total_cost = fwd.cost_usd + rev_raw.cost_usd
        total_in = fwd.input_tokens + rev_raw.input_tokens
        total_out = fwd.output_tokens + rev_raw.output_tokens

        if consistent:
            final_winner = fwd.winner
            final_conf = round(min(0.99, (fwd.confidence + rev_raw.confidence) / 2.0 + 0.05), 4)
            reason = f"Dual-order consistent: {final_winner}."
        else:
            if strategy == "escalate" and self.escalation_provider is not None:
                esc_fwd = await self.escalation_provider.judge_pairwise(
                    sample.prompt,
                    sample.response_a,
                    sample.response_b,
                    rubric=rubric,
                    sample_id=sample.sample_id,
                    family_first=sample.model_family_a,
                    family_second=sample.model_family_b,
                    metadata={
                        "true_score_first": sample.human_score_a,
                        "true_score_second": sample.human_score_b or sample.human_score_a,
                    },
                    call_index=10,
                )
                esc_rev = await self.escalation_provider.judge_pairwise(
                    sample.prompt,
                    sample.response_b,
                    sample.response_a,
                    rubric=rubric,
                    sample_id=sample.sample_id,
                    family_first=sample.model_family_b,
                    family_second=sample.model_family_a,
                    metadata={
                        "true_score_first": sample.human_score_b or sample.human_score_a,
                        "true_score_second": sample.human_score_a,
                    },
                    call_index=11,
                )
                total_cost += esc_fwd.cost_usd + esc_rev.cost_usd
                total_in += esc_fwd.input_tokens + esc_rev.input_tokens
                total_out += esc_fwd.output_tokens + esc_rev.output_tokens
                esc_rev_mapped = _invert_winner(esc_rev.winner)
                if esc_fwd.winner == esc_rev_mapped:
                    final_winner = esc_fwd.winner
                    final_conf = round((esc_fwd.confidence + esc_rev.confidence) / 2.0, 4)
                    consistent = True
                    reason = f"Order conflict escalated to {self.escalation_provider.name} -> consistent {final_winner}."
                else:
                    final_winner = "tie"
                    final_conf = 0.35
                    reason = f"Order conflict remained after escalation -> resolved as tie."
            elif strategy == "confidence_weighted":
                if abs(fwd.confidence - rev_raw.confidence) < 0.08:
                    final_winner = "tie"
                else:
                    final_winner = fwd.winner if fwd.confidence > rev_raw.confidence else rev_mapped
                final_conf = round(abs(fwd.confidence - rev_raw.confidence), 4)
                reason = f"Order conflict resolved by confidence weighting -> {final_winner}."
            else:
                final_winner = "tie"
                final_conf = 0.40
                reason = f"Order conflict ({fwd.winner} vs {rev_mapped}) -> forced tie."

        return PairwiseJudgment(
            sample_id=sample.sample_id,
            judge_name=self.provider.name,
            winner=final_winner,
            confidence=final_conf,
            reasoning=reason,
            forward_winner=fwd.winner,
            reverse_winner=rev_mapped,
            position_consistent=consistent,
            input_tokens=total_in,
            output_tokens=total_out,
            cost_usd=round(total_cost, 7),
            latency_ms=round(fwd.latency_ms + rev_raw.latency_ms, 2),
        )

    async def audit(
        self,
        samples: Sequence[GoldenSample],
        *,
        rubric: RubricSpec | None = None,
        strategy: Literal["tie", "confidence_weighted", "escalate"] = "escalate",
    ) -> tuple[PositionBiasReport, list[PairwiseJudgment]]:
        """Run full position bias audit across pairwise samples."""
        judgments: list[PairwiseJudgment] = []
        raw_flips = 0
        mitigated_flips = 0
        first_slot_wins = 0
        second_slot_wins = 0
        # For McNemar's test on discordant flips:
        # b = both orders picked slot 1 (fwd='A', rev_raw='A' -> rev_mapped='B')
        # c = both orders picked slot 2 (fwd='B', rev_raw='B' -> rev_mapped='A')
        slot1_both = 0
        slot2_both = 0
        raw_agree = 0
        mit_agree = 0
        n_with_gt = 0

        for s in samples:
            j = await self.evaluate_dual_order(s, rubric=rubric, strategy=strategy)
            judgments.append(j)
            fwd_w = j.forward_winner or "tie"
            rev_mapped = j.reverse_winner or "tie"
            rev_slot = _invert_winner(rev_mapped)  # slot winner in reverse call

            if fwd_w != rev_mapped:
                raw_flips += 1
            if not j.position_consistent:
                mitigated_flips += 1

            # Count raw slot selections across both forward and reverse calls
            for slot_w in (fwd_w, rev_slot):
                if slot_w == "A":
                    first_slot_wins += 1
                elif slot_w == "B":
                    second_slot_wins += 1

            if fwd_w == "A" and rev_slot == "A":
                slot1_both += 1
            elif fwd_w == "B" and rev_slot == "B":
                slot2_both += 1

            if s.human_pairwise_winner is not None:
                n_with_gt += 1
                if fwd_w == s.human_pairwise_winner:
                    raw_agree += 1
                if j.winner == s.human_pairwise_winner:
                    mit_agree += 1

        n = max(len(samples), 1)
        total_calls = 2 * n
        # Exact binomial test (exact McNemar) on slot1_both vs slot2_both
        discordant = slot1_both + slot2_both
        if discordant > 0:
            p_val = float(stats.binomtest(slot1_both, discordant, p=0.5).pvalue)
        else:
            p_val = 1.0

        raw_flip_rate = raw_flips / n
        mit_flip_rate = mitigated_flips / n
        first_rate = first_slot_wins / total_calls
        second_rate = second_slot_wins / total_calls

        report = PositionBiasReport(
            judge_name=self.provider.name,
            n_pairs=len(samples),
            raw_flip_rate=round(raw_flip_rate, 4),
            raw_consistency_rate=round(1.0 - raw_flip_rate, 4),
            first_position_win_rate=round(first_rate, 4),
            second_position_win_rate=round(second_rate, 4),
            first_position_skew=round(first_rate - second_rate, 4),
            mcnemar_p_value=round(p_val, 5),
            statistically_significant=bool(p_val < 0.05),
            mitigated_flip_rate=round(mit_flip_rate, 4),
            raw_pairwise_agreement=round(raw_agree / max(n_with_gt, 1), 4),
            mitigated_pairwise_agreement=round(mit_agree / max(n_with_gt, 1), 4),
            resolution_strategy=strategy,
        )
        return report, judgments
