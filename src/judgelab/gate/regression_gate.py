"""Declarative Judge Regression Gate for CI/CD ("Who Judges the Judge")."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import yaml
from pydantic import BaseModel

from judgelab.metrics.agreement import cohen_kappa, paired_bootstrap_diff
from judgelab.models import (
    AgreementReport,
    GateCheckItem,
    GateReport,
    LengthBiasReport,
    PositionBiasReport,
    SelfPreferenceReport,
)


class GateThresholds(BaseModel):
    min_cohen_kappa_weighted: float = 0.72
    min_krippendorff_alpha: float = 0.72
    min_spearman_rho: float = 0.78
    min_pairwise_agreement: float = 0.78
    max_position_flip_rate: float = 0.06
    max_abs_length_bias_corr: float = 0.18
    max_self_preference_index: float = 0.06
    max_ece: float = 0.15
    max_regression_drop_kappa: float = 0.025
    bootstrap_resamples: int = 1000
    confidence_level: float = 0.95


class GatePolicy(BaseModel):
    policy_name: str = "production_judge_gate_v1"
    description: str = ""
    thresholds: GateThresholds = GateThresholds()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GatePolicy":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)


class JudgeRegressionGate:
    """Evaluates whether a candidate Judge/Rubric meets all agreement, bias, and non-regression thresholds."""

    def __init__(self, policy: GatePolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        agreement: AgreementReport,
        *,
        position_bias: PositionBiasReport | None = None,
        length_bias: LengthBiasReport | None = None,
        self_preference: SelfPreferenceReport | None = None,
        y_true: Sequence[int] | None = None,
        y_baseline: Sequence[int] | None = None,
        y_candidate: Sequence[int] | None = None,
    ) -> GateReport:
        t = self.policy.thresholds
        checks: list[GateCheckItem] = [
            GateCheckItem(
                metric="cohen_kappa_quadratic",
                actual=agreement.cohen_kappa_quadratic.value,
                threshold=t.min_cohen_kappa_weighted,
                operator=">=",
                passed=agreement.cohen_kappa_quadratic.value >= t.min_cohen_kappa_weighted,
                detail=f"95% CI [{agreement.cohen_kappa_quadratic.ci_low}, {agreement.cohen_kappa_quadratic.ci_high}]",
            ),
            GateCheckItem(
                metric="krippendorff_alpha_ordinal",
                actual=agreement.krippendorff_alpha_ordinal.value,
                threshold=t.min_krippendorff_alpha,
                operator=">=",
                passed=agreement.krippendorff_alpha_ordinal.value >= t.min_krippendorff_alpha,
                detail=f"95% CI [{agreement.krippendorff_alpha_ordinal.ci_low}, {agreement.krippendorff_alpha_ordinal.ci_high}]",
            ),
            GateCheckItem(
                metric="spearman_rho",
                actual=agreement.spearman_rho.value,
                threshold=t.min_spearman_rho,
                operator=">=",
                passed=agreement.spearman_rho.value >= t.min_spearman_rho,
                detail=f"95% CI [{agreement.spearman_rho.ci_low}, {agreement.spearman_rho.ci_high}]",
            ),
            GateCheckItem(
                metric="ece",
                actual=agreement.ece,
                threshold=t.max_ece,
                operator="<=",
                passed=agreement.ece <= t.max_ece,
                detail="Expected Calibration Error",
            ),
        ]

        if position_bias is not None:
            checks.append(
                GateCheckItem(
                    metric="position_flip_rate (mitigated)",
                    actual=position_bias.mitigated_flip_rate,
                    threshold=t.max_position_flip_rate,
                    operator="<=",
                    passed=position_bias.mitigated_flip_rate <= t.max_position_flip_rate,
                    detail=f"raw_flip={position_bias.raw_flip_rate}, strategy={position_bias.resolution_strategy}",
                )
            )
            checks.append(
                GateCheckItem(
                    metric="pairwise_agreement (mitigated)",
                    actual=position_bias.mitigated_pairwise_agreement,
                    threshold=t.min_pairwise_agreement,
                    operator=">=",
                    passed=position_bias.mitigated_pairwise_agreement >= t.min_pairwise_agreement,
                    detail=f"raw_agree={position_bias.raw_pairwise_agreement}",
                )
            )

        if length_bias is not None:
            checks.append(
                GateCheckItem(
                    metric="abs_length_bias_corr (debiased)",
                    actual=round(abs(length_bias.debiased_spearman_corr), 4),
                    threshold=t.max_abs_length_bias_corr,
                    operator="<=",
                    passed=abs(length_bias.debiased_spearman_corr) <= t.max_abs_length_bias_corr,
                    detail=f"raw_corr={length_bias.spearman_delta_corr}, slope={length_bias.ols_slope_per_1k_chars}",
                )
            )

        if self_preference is not None:
            eff_spi = (
                abs(self_preference.cross_family_jury_spi)
                if self_preference.jury_judges
                else abs(self_preference.self_preference_index)
            )
            checks.append(
                GateCheckItem(
                    metric="self_preference_index",
                    actual=round(eff_spi, 4),
                    threshold=t.max_self_preference_index,
                    operator="<=",
                    passed=eff_spi <= t.max_self_preference_index,
                    detail=f"single_spi={self_preference.self_preference_index}, jury_spi={self_preference.cross_family_jury_spi}",
                )
            )

        baseline_cmp = None
        if y_true is not None and y_baseline is not None and y_candidate is not None:
            baseline_cmp = paired_bootstrap_diff(
                lambda a, b: cohen_kappa(a, b, "quadratic"),
                y_true,
                y_baseline,
                y_candidate,
                n_resamples=t.bootstrap_resamples,
                confidence=t.confidence_level,
            )
            regressed = bool(
                baseline_cmp["significant_regression"]
                and (-baseline_cmp["diff"] > t.max_regression_drop_kappa)
            )
            checks.append(
                GateCheckItem(
                    metric="non_regression_vs_baseline_kappa",
                    actual=round(-baseline_cmp["diff"], 4),
                    threshold=t.max_regression_drop_kappa,
                    operator="<=",
                    passed=not regressed,
                    detail=(
                        f"diff={baseline_cmp['diff']}, 95% CI [{baseline_cmp['ci_low']}, "
                        f"{baseline_cmp['ci_high']}], p={baseline_cmp['p_value']}"
                    ),
                )
            )

        return GateReport(
            policy_name=self.policy.policy_name,
            judge_name=agreement.judge_name,
            rubric_id=agreement.rubric_id,
            passed=all(c.passed for c in checks),
            checks=checks,
            baseline_comparison=baseline_cmp,
        )
