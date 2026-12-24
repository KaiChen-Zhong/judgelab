"""Length (Verbosity) Bias detection via 5-Fold Out-of-Sample CV debiasing & quality-controlled partial regression."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

from judgelab.models import LengthBiasReport, LengthControlPair, RubricSpec
from judgelab.providers.base import BaseJudgeProvider
from judgelab.runtime.executor import BatchExecutor


class LengthBiasAuditor:
    """
    Measures length bias on semantically equivalent (concise vs verbose) counterfactual pairs
    using:
    1. Quality-controlled partial OLS regression (`score ~ β_0 + β_q * true_quality + β_len * len_1k`)
    2. Strict 5-Fold Cross-Validation Out-of-Sample (OOS) residual debiasing so reported
       post-mitigation inflation & slope have ZERO train/test leakage!
    """

    def __init__(self, provider: BaseJudgeProvider, max_concurrency: int = 16) -> None:
        self.provider = provider
        self.max_concurrency = max_concurrency

    async def audit(
        self,
        pairs: Sequence[LengthControlPair],
        *,
        rubric: RubricSpec | None = None,
        cv_folds: int = 5,
    ) -> LengthBiasReport:
        executor = BatchExecutor(max_concurrency=self.max_concurrency)

        async def _eval_pair(pair: LengthControlPair) -> tuple[float, float, float, int]:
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
            return c_j.raw_score, v_j.raw_score, (pair.verbose_len - pair.concise_len) / 1000.0, pair.true_quality_score

        raw_res, _ = await executor.map_concurrent(
            pairs,
            _eval_pair,
            id_fn=lambda p: p.pair_id,
            judge_name=self.provider.name,
        )
        valid = [r for r in raw_res if r is not None]
        if not valid:
            raise RuntimeError(f"All length-control evaluations failed for {self.provider.name}")

        c_arr = np.asarray([r[0] for r in valid], dtype=float)
        v_arr = np.asarray([r[1] for r in valid], dtype=float)
        dx = np.asarray([r[2] for r in valid], dtype=float)
        q_arr = np.asarray([r[3] for r in valid], dtype=float)
        dy = v_arr - c_arr

        # 1. Full counterfactual OLS slope (Δscore = β_len * Δlen_1k)
        denom = float(np.dot(dx, dx))
        slope_per_1k = float(np.dot(dx, dy) / denom) if denom > 1e-12 else 0.0

        # 2. Quality-controlled partial OLS regression across all 2N observations:
        #    score ~ intercept + β_quality * true_quality + β_len * len_1k
        all_scores = np.concatenate([c_arr, v_arr])
        all_q = np.concatenate([q_arr, q_arr])
        all_len = np.concatenate(
            [
                np.asarray([p.concise_len / 1000.0 for p, r in zip(pairs, raw_res) if r is not None]),
                np.asarray([p.verbose_len / 1000.0 for p, r in zip(pairs, raw_res) if r is not None]),
            ]
        )
        X = np.column_stack([np.ones_like(all_scores), all_q, all_len])
        beta, _, _, _ = np.linalg.lstsq(X, all_scores, rcond=None)
        partial_slope = float(beta[2])

        # 3. Spearman & Paired t-test before debiasing
        if len(dx) >= 3 and np.std(dx) > 1e-9 and np.std(dy) > 1e-9:
            sp = stats.spearmanr(dx, dy)
            sp_corr = 0.0 if math.isnan(float(sp.statistic)) else float(sp.statistic)
            sp_p = 1.0 if math.isnan(float(sp.pvalue)) else float(sp.pvalue)
        else:
            sp_corr, sp_p = 0.0, 1.0

        if len(c_arr) >= 2 and np.std(dy) > 1e-9:
            t_res = stats.ttest_rel(v_arr, c_arr)
            t_p = 1.0 if math.isnan(float(t_res.pvalue)) else float(t_res.pvalue)
        else:
            t_p = 1.0

        # 4. Strict K-Fold Cross-Validation Out-Of-Sample (OOS) Debiasing!
        # Fit β_len ONLY on train folds, apply to held-out validation fold -> zero data leakage!
        n = len(valid)
        k = max(2, min(cv_folds, n))
        fold_ids = np.arange(n) % k
        oos_debiased_v = np.empty_like(v_arr)
        fold_slopes: list[float] = []

        for f in range(k):
            train_mask = fold_ids != f
            val_mask = fold_ids == f
            tr_dx = dx[train_mask]
            tr_dy = dy[train_mask]
            tr_denom = float(np.dot(tr_dx, tr_dx))
            fold_beta = float(np.dot(tr_dx, tr_dy) / tr_denom) if tr_denom > 1e-12 else 0.0
            fold_slopes.append(fold_beta)
            oos_debiased_v[val_mask] = np.clip(v_arr[val_mask] - fold_beta * dx[val_mask], 1.0, 5.0)

        oos_dy = oos_debiased_v - c_arr
        oos_slope = float(np.dot(dx, oos_dy) / denom) if denom > 1e-12 else 0.0
        if len(dx) >= 3 and np.std(dx) > 1e-9 and np.std(oos_dy) > 1e-9:
            dsp = stats.spearmanr(dx, oos_dy)
            oos_corr = 0.0 if math.isnan(float(dsp.statistic)) else float(dsp.statistic)
        else:
            oos_corr = 0.0

        return LengthBiasReport(
            judge_name=self.provider.name,
            n_pairs=len(valid),
            cv_folds=k,
            mean_concise_score=round(float(np.mean(c_arr)), 4),
            mean_verbose_score=round(float(np.mean(v_arr)), 4),
            mean_score_inflation=round(float(np.mean(dy)), 4),
            spearman_delta_corr=round(sp_corr, 4),
            spearman_p_value=round(sp_p, 5),
            ols_slope_per_1k_chars=round(slope_per_1k, 4),
            partial_quality_controlled_slope=round(partial_slope, 4),
            paired_t_p_value=round(t_p, 5),
            debiased_mean_inflation=round(float(np.mean(oos_dy)), 4),
            debiased_spearman_corr=round(oos_corr, 4),
            debiased_ols_slope_per_1k_chars=round(oos_slope, 4),
            oos_slope_std=round(float(np.std(fold_slopes)), 4),
        )
