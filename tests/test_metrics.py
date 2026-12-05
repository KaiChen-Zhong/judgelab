"""Unit tests for JudgeLab statistical agreement metrics."""

from __future__ import annotations

import pytest

from judgelab.metrics.agreement import (
    bootstrap_ci,
    cohen_kappa,
    expected_calibration_error,
    fleiss_kappa,
    kendall_tau,
    krippendorff_alpha,
    paired_bootstrap_diff,
    spearman_rho,
)


def test_cohen_kappa_perfect_and_weighted() -> None:
    y = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert cohen_kappa(y, y, "unweighted") == pytest.approx(1.0)
    assert cohen_kappa(y, y, "linear") == pytest.approx(1.0)
    assert cohen_kappa(y, y, "quadratic") == pytest.approx(1.0)

    # Off-by-1 errors should give quadratic κ > linear κ > unweighted κ
    y_pred = [1, 2, 4, 4, 5, 1, 3, 3, 4, 4]
    k_u = cohen_kappa(y, y_pred, "unweighted")
    k_l = cohen_kappa(y, y_pred, "linear")
    k_q = cohen_kappa(y, y_pred, "quadratic")
    assert 0.5 < k_u < k_l < k_q < 1.0


def test_fleiss_kappa_inter_rater() -> None:
    # Perfect 3-rater agreement
    perfect = [[1, 1, 1], [3, 3, 3], [5, 5, 5], [2, 2, 2], [4, 4, 4]]
    assert fleiss_kappa(perfect) == pytest.approx(1.0)

    # Partial agreement
    partial = [[1, 1, 2], [3, 3, 3], [5, 5, 4], [2, 2, 2], [4, 4, 4]]
    fk = fleiss_kappa(partial)
    assert 0.6 < fk < 0.95


def test_krippendorff_alpha_scales_and_missing() -> None:
    r1 = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    r2 = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert krippendorff_alpha([r1, r2], level="nominal") == pytest.approx(1.0)
    assert krippendorff_alpha([r1, r2], level="ordinal") == pytest.approx(1.0)
    assert krippendorff_alpha([r1, r2], level="interval") == pytest.approx(1.0)

    # With missing values (None) and mild disagreement
    m1 = [1, 2, 3, None, 5, 1, 2, 3, 4, 5]
    m2 = [1, 2, 4, 4, 5, 1, 2, 3, 4, 4]
    m3 = [1, None, 3, 4, 5, 2, 2, 3, 4, 5]
    alpha_ord = krippendorff_alpha([m1, m2, m3], level="ordinal")
    assert 0.80 < alpha_ord < 1.0


def test_rank_correlations_and_ece() -> None:
    a = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    b = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert spearman_rho(a, b) == pytest.approx(1.0)
    assert kendall_tau(a, b) == pytest.approx(1.0)

    # Perfectly calibrated predictions -> ECE == 0
    ece = expected_calibration_error([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], [1]*9 + [0])
    assert ece == pytest.approx(0.0, abs=1e-6)


def test_bootstrap_ci_and_paired_significance() -> None:
    y_true = [1, 2, 3, 4, 5] * 20
    y_base = [1, 3, 2, 5, 4] * 20
    y_good = [1, 2, 3, 4, 5] * 18 + [1, 2, 4, 4, 5] * 2

    ci = bootstrap_ci(lambda a, b: cohen_kappa(a, b, "quadratic"), y_true, y_good, n_resamples=200)
    assert ci.ci_low <= ci.value <= ci.ci_high
    assert ci.value > 0.95

    diff = paired_bootstrap_diff(
        lambda a, b: cohen_kappa(a, b, "quadratic"),
        y_true,
        y_base,
        y_good,
        n_resamples=200,
    )
    assert diff["significant_improvement"] is True
    assert diff["significant_regression"] is False
    assert diff["diff"] > 0.1
