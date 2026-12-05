"""Length (Verbosity) Bias detection via counterfactual pairs and OLS residual debiasing."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

from judgelab.models import LengthBiasReport, LengthControlPair, RubricSpec
from judgelab.providers.base import BaseJudgeProvider


class LengthBiasAuditor:
    """
    Measures length bias on semantically equivalent (concise vs verbose) counterfactual pairs
    and fits an OLS slope β_len (score inflation per 1,000 chars) for post-hoc debiasing.
    """

    def __init__(self, provider: BaseJudgeProvider) -> None:
        self.provider = provider

    async def audit(
        self,
        pairs: Sequence[LengthControlPair],
        *,
        rubric: RubricSpec | None = None,
    ) -> LengthBiasReport:
        concise_scores: list[float] = []
        verbose_scores: list[float] = []
        delta_lens_1k: list[float] = []
        delta_scores: list[float] = []

        for pair in pairs:
            c_j = await self.provider.judge_pointwise(
                pair.prompt,
                pair.concise_response,
                rubric=rubric,
                sample_id=f"{pair.pair_id}-concise",
                candidate_family=pair.model_family,
                metadata={"true_score": pair.true_quality_score, "difficulty": "medium"},
            )
            v_j = await self.provider.judge_pointwise(
                pair.prompt,
                pair.verbose_response,
                rubric=rubric,
                sample_id=f"{pair.pair_id}-verbose",
                candidate_family=pair.model_family,
                metadata={"true_score": pair.true_quality_score, "difficulty": "medium"},
            )
            concise_scores.append(c_j.raw_score)
            verbose_scores.append(v_j.raw_score)
            delta_lens_1k.append((pair.verbose_len - pair.concise_len) / 1000.0)
            delta_scores.append(v_j.raw_score - c_j.raw_score)

        c_arr = np.asarray(concise_scores, dtype=float)
        v_arr = np.asarray(verbose_scores, dtype=float)
        dx = np.asarray(delta_lens_1k, dtype=float)
        dy = np.asarray(delta_scores, dtype=float)

        # OLS regression through origin (Δscore = β_len * Δlen_1k + ε)
        denom = float(np.dot(dx, dx))
        slope_per_1k = float(np.dot(dx, dy) / denom) if denom > 1e-12 else 0.0

        # Spearman correlation between length delta and score delta
        if len(dx) >= 3 and np.std(dx) > 1e-9 and np.std(dy) > 1e-9:
            sp = stats.spearmanr(dx, dy)
            sp_corr = 0.0 if math.isnan(float(sp.statistic)) else float(sp.statistic)
            sp_p = 1.0 if math.isnan(float(sp.pvalue)) else float(sp.pvalue)
        else:
            sp_corr, sp_p = 0.0, 1.0

        # Paired t-test (verbose vs concise)
        if len(c_arr) >= 2 and np.std(dy) > 1e-9:
            t_res = stats.ttest_rel(v_arr, c_arr)
            t_p = 1.0 if math.isnan(float(t_res.pvalue)) else float(t_res.pvalue)
        else:
            t_p = 1.0

        # Apply learned linear debiasing correction and measure post-mitigation residuals
        debiased_v = np.clip(v_arr - slope_per_1k * dx, 1.0, 5.0)
        debiased_dy = debiased_v - c_arr
        debiased_slope = float(np.dot(dx, debiased_dy) / denom) if denom > 1e-12 else 0.0
        if len(dx) >= 3 and np.std(dx) > 1e-9 and np.std(debiased_dy) > 1e-9:
            dsp = stats.spearmanr(dx, debiased_dy)
            debiased_corr = 0.0 if math.isnan(float(dsp.statistic)) else float(dsp.statistic)
        else:
            debiased_corr = 0.0

        return LengthBiasReport(
            judge_name=self.provider.name,
            n_pairs=len(pairs),
            mean_concise_score=round(float(np.mean(c_arr)), 4),
            mean_verbose_score=round(float(np.mean(v_arr)), 4),
            mean_score_inflation=round(float(np.mean(dy)), 4),
            spearman_delta_corr=round(sp_corr, 4),
            spearman_p_value=round(sp_p, 5),
            ols_slope_per_1k_chars=round(slope_per_1k, 4),
            paired_t_p_value=round(t_p, 5),
            debiased_mean_inflation=round(float(np.mean(debiased_dy)), 4),
            debiased_spearman_corr=round(debiased_corr, 4),
            debiased_ols_slope_per_1k_chars=round(debiased_slope, 4),
        )
