"""Statistical agreement, confidence calibration, and Bad Case analysis for LLM-as-a-Judge."""

from judgelab.metrics.agreement import (
    bootstrap_ci,
    cohen_kappa,
    confusion_matrix,
    evaluate_agreement,
    expected_calibration_error,
    fleiss_kappa,
    human_quadratic_kappa_ceiling,
    kendall_tau,
    krippendorff_alpha,
    paired_bootstrap_diff,
    spearman_rho,
)
from judgelab.metrics.bad_cases import analyze_bad_cases, render_bad_case_markdown
from judgelab.metrics.calibration import ConfidenceCalibrator, ScoreScaleCalibrator

__all__ = [
    "cohen_kappa",
    "fleiss_kappa",
    "human_quadratic_kappa_ceiling",
    "krippendorff_alpha",
    "spearman_rho",
    "kendall_tau",
    "expected_calibration_error",
    "confusion_matrix",
    "bootstrap_ci",
    "paired_bootstrap_diff",
    "evaluate_agreement",
    "ConfidenceCalibrator",
    "ScoreScaleCalibrator",
    "analyze_bad_cases",
    "render_bad_case_markdown",
]
