"""Statistical agreement & meta-evaluation metrics for LLM-as-a-Judge."""

from judgelab.metrics.agreement import (
    bootstrap_ci,
    cohen_kappa,
    confusion_matrix,
    evaluate_agreement,
    expected_calibration_error,
    fleiss_kappa,
    kendall_tau,
    krippendorff_alpha,
    paired_bootstrap_diff,
    spearman_rho,
)

__all__ = [
    "cohen_kappa",
    "fleiss_kappa",
    "krippendorff_alpha",
    "spearman_rho",
    "kendall_tau",
    "expected_calibration_error",
    "confusion_matrix",
    "bootstrap_ci",
    "paired_bootstrap_diff",
    "evaluate_agreement",
]
