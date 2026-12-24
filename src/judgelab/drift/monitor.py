"""Statistical Drift Monitoring (Golden-Set labeled drift + Unlabeled Online Production Traffic drift)."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy import stats

from judgelab.models import DriftReport, OnlineDriftReport
from judgelab.storage import JudgeLabStorage


def compute_psi(
    baseline: Sequence[float],
    current: Sequence[float],
    bins: Sequence[float] = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5),
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and current score distributions."""
    b_counts, _ = np.histogram(baseline, bins=bins)
    c_counts, _ = np.histogram(current, bins=bins)
    b_pct = np.maximum(b_counts / max(len(baseline), 1), eps)
    c_pct = np.maximum(c_counts / max(len(current), 1), eps)
    b_pct /= b_pct.sum()
    c_pct /= c_pct.sum()
    psi = float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))
    return max(0.0, psi)


class DriftMonitor:
    """
    Monitors both:
    1. Labeled Golden-Set Regression Drift (KS + PSI + Wasserstein + κ drop)
    2. Unlabeled Online Production Traffic Drift (score distribution + confidence left-shift + escalation/parse-error spike)
       -> recommends active HITL sampling batch size.
    """

    def __init__(
        self,
        storage: JudgeLabStorage | None = None,
        *,
        ks_alpha: float = 0.05,
        psi_warn: float = 0.10,
        psi_critical: float = 0.25,
        kappa_drop_warn: float = 0.03,
        kappa_drop_critical: float = 0.06,
    ) -> None:
        self.storage = storage
        self.ks_alpha = ks_alpha
        self.psi_warn = psi_warn
        self.psi_critical = psi_critical
        self.kappa_drop_warn = kappa_drop_warn
        self.kappa_drop_critical = kappa_drop_critical

    def compare(
        self,
        judge_name: str,
        baseline_scores: Sequence[float],
        current_scores: Sequence[float],
        *,
        baseline_kappa: float,
        current_kappa: float,
        baseline_version: str = "baseline",
        current_version: str = "current",
    ) -> DriftReport:
        b_arr = np.asarray(baseline_scores, dtype=float)
        c_arr = np.asarray(current_scores, dtype=float)

        ks_res = stats.ks_2samp(b_arr, c_arr)
        ks_stat = float(ks_res.statistic)
        ks_p = float(ks_res.pvalue)
        psi = compute_psi(b_arr, c_arr)
        w_dist = float(stats.wasserstein_distance(b_arr, c_arr))
        mean_shift = float(np.mean(c_arr) - np.mean(b_arr))
        std_shift = float(np.std(c_arr) - np.std(b_arr))
        kappa_drop = float(baseline_kappa - current_kappa)

        alerts: list[str] = []
        severity_rank = 0

        if ks_p < self.ks_alpha:
            alerts.append(
                f"KS test detected significant score distribution shift (D={ks_stat:.4f}, p={ks_p:.5f} < {self.ks_alpha})."
            )
            severity_rank = max(severity_rank, 1 if ks_stat < 0.15 else 2)

        if psi >= self.psi_critical:
            alerts.append(f"PSI={psi:.4f} >= {self.psi_critical} (CRITICAL population shift).")
            severity_rank = 2
        elif psi >= self.psi_warn:
            alerts.append(f"PSI={psi:.4f} >= {self.psi_warn} (WARNING moderate shift).")
            severity_rank = max(severity_rank, 1)

        if kappa_drop >= self.kappa_drop_critical:
            alerts.append(f"Cohen's κ dropped by {kappa_drop:.4f} >= {self.kappa_drop_critical} (CRITICAL).")
            severity_rank = 2
        elif kappa_drop >= self.kappa_drop_warn:
            alerts.append(f"Cohen's κ dropped by {kappa_drop:.4f} >= {self.kappa_drop_warn} (WARNING).")
            severity_rank = max(severity_rank, 1)

        status: Literal["OK", "WARNING", "CRITICAL"] = (
            "CRITICAL" if severity_rank == 2 else ("WARNING" if severity_rank == 1 else "OK")
        )

        return DriftReport(
            judge_name=judge_name,
            baseline_version=baseline_version,
            current_version=current_version,
            n_samples=len(current_scores),
            ks_statistic=round(ks_stat, 4),
            ks_p_value=round(ks_p, 6),
            psi=round(psi, 4),
            wasserstein_distance=round(w_dist, 4),
            mean_shift=round(mean_shift, 4),
            std_shift=round(std_shift, 4),
            baseline_kappa=round(baseline_kappa, 4),
            current_kappa=round(current_kappa, 4),
            kappa_drop=round(kappa_drop, 4),
            status=status,
            alerts=alerts,
        )

    def compare_unlabeled_online(
        self,
        judge_name: str,
        baseline_scores: Sequence[float],
        online_scores: Sequence[float],
        baseline_confidences: Sequence[float],
        online_confidences: Sequence[float],
        *,
        escalation_rate_baseline: float = 0.25,
        escalation_rate_online: float = 0.25,
        parse_failure_rate_online: float = 0.0,
    ) -> OnlineDriftReport:
        """
        Monitor unlabeled live production traffic where human ground truth is not yet available.
        Combines score distribution drift + confidence left-shift + escalation/parse-error spikes
        and computes an active-sampling HITL audit budget.
        """
        b_s = np.asarray(baseline_scores, dtype=float)
        o_s = np.asarray(online_scores, dtype=float)
        b_c = np.asarray(baseline_confidences, dtype=float)
        o_c = np.asarray(online_confidences, dtype=float)

        ks_s = stats.ks_2samp(b_s, o_s)
        ks_c = stats.ks_2samp(b_c, o_c)
        psi = compute_psi(b_s, o_s)
        conf_shift = float(np.mean(o_c) - np.mean(b_c))
        esc_delta = escalation_rate_online - escalation_rate_baseline

        alerts: list[str] = []
        severity = 0

        if psi >= self.psi_critical or (float(ks_s.pvalue) < self.ks_alpha and float(ks_s.statistic) >= 0.15):
            alerts.append(f"Online score distribution shifted sharply (PSI={psi:.4f}, KS D={float(ks_s.statistic):.4f}).")
            severity = 2
        elif psi >= self.psi_warn or float(ks_s.pvalue) < self.ks_alpha:
            alerts.append(f"Moderate online score distribution shift (PSI={psi:.4f}, KS p={float(ks_s.pvalue):.5f}).")
            severity = max(severity, 1)

        if conf_shift <= -0.08 and float(ks_c.pvalue) < self.ks_alpha:
            alerts.append(f"Judge confidence left-shifted by {conf_shift:.4f} (possible OOD user queries).")
            severity = max(severity, 2 if conf_shift <= -0.15 else 1)

        if esc_delta >= 0.12:
            alerts.append(f"Cascade escalation rate spiked from {escalation_rate_baseline:.1%} to {escalation_rate_online:.1%}.")
            severity = max(severity, 1)

        if parse_failure_rate_online >= 0.03:
            alerts.append(f"Parse failure / DLQ rate elevated at {parse_failure_rate_online:.2%} >= 3.0%.")
            severity = 2

        status: Literal["OK", "WARNING", "CRITICAL"] = (
            "CRITICAL" if severity == 2 else ("WARNING" if severity == 1 else "OK")
        )
        # Active sampling recommendation for human spot-check
        hitl_budget = 0 if status == "OK" else (25 if status == "WARNING" else 60)

        return OnlineDriftReport(
            judge_name=judge_name,
            n_baseline=len(baseline_scores),
            n_online=len(online_scores),
            score_ks_stat=round(float(ks_s.statistic), 4),
            score_ks_p_value=round(float(ks_s.pvalue), 6),
            score_psi=round(psi, 4),
            confidence_mean_shift=round(conf_shift, 4),
            confidence_ks_p_value=round(float(ks_c.pvalue), 6),
            escalation_rate_baseline=round(escalation_rate_baseline, 4),
            escalation_rate_online=round(escalation_rate_online, 4),
            parse_failure_rate_online=round(parse_failure_rate_online, 4),
            recommended_hitl_sample_count=hitl_budget,
            status=status,
            alerts=alerts,
        )

    async def save_snapshot(
        self, snapshot_id: str, judge_name: str, version_tag: str, scores: Sequence[float], kappa: float
    ) -> None:
        if self.storage is not None:
            await self.storage.save_drift_snapshot(
                snapshot_id, judge_name, version_tag, [float(s) for s in scores], float(kappa)
            )

    async def record_report(self, report: DriftReport) -> None:
        if self.storage is not None:
            await self.storage.save_drift_report(report)
