"""Rigorous statistical agreement metrics for JudgeLab (Cohen's κ, Fleiss' κ, Krippendorff's α, Spearman ρ, ECE, Bootstrap CI)."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy import stats

from judgelab.models import (
    AgreementReport,
    GoldenSample,
    MetricWithCI,
    PointwiseJudgment,
    RubricSpec,
)
from judgelab.providers.base import BaseJudgeProvider


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[int] = (1, 2, 3, 4, 5)
) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            mat[idx[t], idx[p]] += 1
    return mat.tolist()


def cohen_kappa(
    y1: Sequence[int],
    y2: Sequence[int],
    weights: Literal["unweighted", "linear", "quadratic"] = "unweighted",
    labels: Sequence[int] = (1, 2, 3, 4, 5),
) -> float:
    """Compute Cohen's Kappa (unweighted, linear-weighted, or quadratic-weighted)."""
    n = len(y1)
    if n == 0 or n != len(y2):
        return 0.0
    k = len(labels)
    mat = np.array(confusion_matrix(y1, y2, labels=labels), dtype=float)
    total = mat.sum()
    if total == 0:
        return 0.0

    # Expected matrix under independence
    hist1 = mat.sum(axis=1)
    hist2 = mat.sum(axis=0)
    expected = np.outer(hist1, hist2) / total

    # Disagreement weight matrix W[i, j]
    w = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if weights == "unweighted":
                w[i, j] = 0.0 if i == j else 1.0
            elif weights == "linear":
                w[i, j] = abs(i - j) / max(k - 1, 1)
            elif weights == "quadratic":
                w[i, j] = ((i - j) ** 2) / max((k - 1) ** 2, 1)
            else:
                raise ValueError(f"Unsupported weights: {weights}")

    obs_disagreement = float((w * mat).sum())
    exp_disagreement = float((w * expected).sum())
    if exp_disagreement <= 1e-12:
        return 1.0 if obs_disagreement <= 1e-12 else 0.0
    return float(1.0 - (obs_disagreement / exp_disagreement))


def fleiss_kappa(
    ratings_per_item: Sequence[Sequence[int]],
    labels: Sequence[int] = (1, 2, 3, 4, 5),
) -> float:
    """Compute Fleiss' Kappa for multi-annotator categorical ratings (N items x m raters)."""
    valid_items = [row for row in ratings_per_item if len(row) >= 2]
    if not valid_items:
        return 0.0
    label_idx = {lab: i for i, lab in enumerate(labels)}
    N = len(valid_items)
    k = len(labels)
    counts = np.zeros((N, k), dtype=float)
    n_raters_list = []
    for r_i, row in enumerate(valid_items):
        for v in row:
            if v in label_idx:
                counts[r_i, label_idx[v]] += 1
        n_raters_list.append(counts[r_i].sum())

    n_raters = n_raters_list[0]
    if n_raters <= 1 or any(nr != n_raters for nr in n_raters_list):
        # Fallback average n if uneven
        n_raters = float(np.mean(n_raters_list))
        if n_raters <= 1:
            return 0.0

    p_j = counts.sum(axis=0) / (N * n_raters)
    P_i = (np.sum(counts * counts, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j * p_j))
    if abs(1.0 - P_e) <= 1e-12:
        return 1.0 if abs(1.0 - P_bar) <= 1e-12 else 0.0
    return float((P_bar - P_e) / (1.0 - P_e))


def krippendorff_alpha(
    reliability_data: Sequence[Sequence[float | None]],
    level: Literal["nominal", "ordinal", "interval"] = "ordinal",
) -> float:
    """
    Compute Krippendorff's Alpha from a raters x items matrix (None/NaN = missing).
    Implements the exact coincidence-matrix formulation for nominal, ordinal, and interval scales.
    """
    if not reliability_data or not reliability_data[0]:
        return 0.0
    n_items = len(reliability_data[0])
    # Collect non-missing values per item (unit)
    units: list[list[float]] = []
    all_values: list[float] = []
    for u in range(n_items):
        vals = [
            float(row[u])
            for row in reliability_data
            if row[u] is not None and not (isinstance(row[u], float) and math.isnan(row[u]))
        ]
        if len(vals) >= 2:
            units.append(vals)
            all_values.extend(vals)

    if not units:
        return 0.0

    unique_vals = sorted(set(all_values))
    v_count = len(unique_vals)
    if v_count <= 1:
        return 1.0
    val_to_idx = {v: i for i, v in enumerate(unique_vals)}

    # Build coincidence matrix O[c, k]
    O = np.zeros((v_count, v_count), dtype=float)
    for vals in units:
        m_u = len(vals)
        denom = m_u - 1.0
        for i in range(m_u):
            ci = val_to_idx[vals[i]]
            for j in range(m_u):
                if i == j:
                    continue
                kj = val_to_idx[vals[j]]
                O[ci, kj] += 1.0 / denom

    n_c = O.sum(axis=1)
    n_total = float(n_c.sum())
    if n_total <= 1.0:
        return 0.0

    # Expected coincidence matrix E[c, k]
    E = np.outer(n_c, n_c)
    np.fill_diagonal(E, n_c * (n_c - 1.0))
    E /= n_total - 1.0

    # Metric difference squared matrix delta^2[c, k]
    delta2 = np.zeros((v_count, v_count), dtype=float)
    for i in range(v_count):
        for j in range(v_count):
            if i == j:
                delta2[i, j] = 0.0
            elif level == "nominal":
                delta2[i, j] = 1.0
            elif level == "interval":
                delta2[i, j] = (unique_vals[i] - unique_vals[j]) ** 2
            elif level == "ordinal":
                lo, hi = min(i, j), max(i, j)
                g_sum = float(np.sum(n_c[lo : hi + 1])) - (n_c[i] + n_c[j]) / 2.0
                delta2[i, j] = g_sum * g_sum
            else:
                raise ValueError(f"Unsupported level: {level}")

    D_o = float(np.sum(O * delta2))
    D_e = float(np.sum(E * delta2))
    if D_e <= 1e-12:
        return 1.0 if D_o <= 1e-12 else 0.0
    return float(1.0 - (D_o / D_e))


def spearman_rho(y1: Sequence[float], y2: Sequence[float]) -> float:
    if len(y1) < 2:
        return 0.0
    res = stats.spearmanr(y1, y2)
    val = float(res.statistic)
    return 0.0 if math.isnan(val) else val


def kendall_tau(y1: Sequence[float], y2: Sequence[float]) -> float:
    if len(y1) < 2:
        return 0.0
    res = stats.kendalltau(y1, y2)
    val = float(res.statistic)
    return 0.0 if math.isnan(val) else val


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[int | bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over confidence bins."""
    n = len(confidences)
    if n == 0 or n != len(correctness):
        return 0.0
    confs = np.asarray(confidences, dtype=float)
    accs = np.asarray(correctness, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(accs[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def bootstrap_ci(
    metric_fn: Callable[[list[Any], list[Any]], float],
    y1: Sequence[Any],
    y2: Sequence[Any],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> MetricWithCI:
    """Compute point estimate and percentile Bootstrap CI for any paired metric."""
    n = len(y1)
    y1_arr = list(y1)
    y2_arr = list(y2)
    point = float(metric_fn(y1_arr, y2_arr))
    if n < 2:
        return MetricWithCI(value=round(point, 4), ci_low=round(point, 4), ci_high=round(point, 4), n_samples=n)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_resamples, dtype=float)
    indices = rng.integers(0, n, size=(n_resamples, n))
    for b in range(n_resamples):
        idx = indices[b]
        s1 = [y1_arr[i] for i in idx]
        s2 = [y2_arr[i] for i in idx]
        boot_vals[b] = metric_fn(s1, s2)

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(boot_vals, alpha))
    hi = float(np.quantile(boot_vals, 1.0 - alpha))
    return MetricWithCI(
        value=round(point, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        n_samples=n,
    )


def paired_bootstrap_diff(
    metric_fn: Callable[[list[Any], list[Any]], float],
    y_true: Sequence[Any],
    y_baseline: Sequence[Any],
    y_candidate: Sequence[Any],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap significance test comparing candidate Judge vs baseline Judge."""
    n = len(y_true)
    base_val = float(metric_fn(list(y_true), list(y_baseline)))
    cand_val = float(metric_fn(list(y_true), list(y_candidate)))
    observed_diff = cand_val - base_val
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    indices = rng.integers(0, n, size=(n_resamples, n))
    for b in range(n_resamples):
        idx = indices[b]
        yt = [y_true[i] for i in idx]
        yb = [y_baseline[i] for i in idx]
        yc = [y_candidate[i] for i in idx]
        diffs[b] = metric_fn(yt, yc) - metric_fn(yt, yb)

    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.quantile(diffs, alpha))
    ci_high = float(np.quantile(diffs, 1.0 - alpha))
    # Two-sided bootstrap p-value against H0: diff == 0
    p_val = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "baseline_value": round(base_val, 4),
        "candidate_value": round(cand_val, 4),
        "diff": round(observed_diff, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value": round(min(1.0, p_val), 4),
        "significant_regression": bool(ci_high < 0.0),
        "significant_improvement": bool(ci_low > 0.0),
    }


async def evaluate_agreement(
    provider: BaseJudgeProvider,
    samples: Sequence[GoldenSample],
    *,
    rubric: RubricSpec | None = None,
    few_shot_examples: list[dict[str, Any]] | None = None,
    length_slope_per_1k: float = 0.0,
    n_bootstrap: int = 500,
) -> tuple[AgreementReport, list[PointwiseJudgment]]:
    """Run pointwise evaluation of a Judge over a Golden Set and compute full agreement metrics."""
    judgments: list[PointwiseJudgment] = []
    human_scores: list[int] = []
    judge_scores: list[int] = []
    confidences: list[float] = []
    within1_flags: list[int] = []
    total_cost = 0.0

    for sample in samples:
        j = await provider.judge_pointwise(
            sample.prompt,
            sample.response_a,
            rubric=rubric,
            sample_id=sample.sample_id,
            candidate_family=sample.model_family_a,
            few_shot_examples=few_shot_examples,
            metadata={
                "true_score": sample.human_score_a,
                "difficulty": sample.difficulty,
                "domain": sample.domain,
            },
        )
        # Optional length debiasing calibration
        if abs(length_slope_per_1k) > 1e-9:
            extra_len = max(0, len(sample.response_a) - 120) / 1000.0
            debiased = max(1.0, min(5.0, j.raw_score - length_slope_per_1k * extra_len))
            j.debiased_score = round(debiased, 4)
            j.score = max(1, min(5, int(round(debiased))))

        judgments.append(j)
        human_scores.append(sample.human_score_a)
        judge_scores.append(j.score)
        confidences.append(j.confidence)
        within1_flags.append(1 if abs(j.score - sample.human_score_a) <= 1 else 0)
        total_cost += j.cost_usd

    human_annotator_rows = [s.human_annotator_scores for s in samples if s.human_annotator_scores]
    human_fleiss = (
        round(fleiss_kappa(human_annotator_rows), 4) if human_annotator_rows else None
    )

    exact_acc = float(np.mean([1 if h == j else 0 for h, j in zip(human_scores, judge_scores)]))
    within1_acc = float(np.mean(within1_flags))
    mae = float(np.mean([abs(h - j) for h, j in zip(human_scores, judge_scores)]))
    ece = expected_calibration_error(
        confidences, [1 if h == j else 0 for h, j in zip(human_scores, judge_scores)]
    )

    report = AgreementReport(
        judge_name=provider.name,
        rubric_id=rubric.rubric_id if rubric else None,
        n_samples=len(samples),
        cohen_kappa_unweighted=bootstrap_ci(
            lambda a, b: cohen_kappa(a, b, "unweighted"),
            human_scores,
            judge_scores,
            n_resamples=n_bootstrap,
        ),
        cohen_kappa_linear=bootstrap_ci(
            lambda a, b: cohen_kappa(a, b, "linear"),
            human_scores,
            judge_scores,
            n_resamples=n_bootstrap,
        ),
        cohen_kappa_quadratic=bootstrap_ci(
            lambda a, b: cohen_kappa(a, b, "quadratic"),
            human_scores,
            judge_scores,
            n_resamples=n_bootstrap,
        ),
        krippendorff_alpha_ordinal=bootstrap_ci(
            lambda a, b: krippendorff_alpha([a, b], level="ordinal"),
            human_scores,
            judge_scores,
            n_resamples=n_bootstrap,
        ),
        spearman_rho=bootstrap_ci(
            spearman_rho, human_scores, judge_scores, n_resamples=n_bootstrap
        ),
        kendall_tau=bootstrap_ci(
            kendall_tau, human_scores, judge_scores, n_resamples=n_bootstrap
        ),
        exact_accuracy=round(exact_acc, 4),
        within_1_accuracy=round(within1_acc, 4),
        mae=round(mae, 4),
        ece=round(ece, 4),
        human_inter_rater_fleiss_kappa=human_fleiss,
        total_cost_usd=round(total_cost, 6),
        confusion_matrix=confusion_matrix(human_scores, judge_scores),
    )
    return report, judgments
