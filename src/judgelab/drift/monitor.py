"""Statistical Drift Monitoring for LLM-as-a-Judge (Two-sample KS test, PSI, Wasserstein Distance)."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy import stats

from judgelab.models import DriftReport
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
    """Monitors score distribution & agreement drift across periodic Golden Set regressions."""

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
        severity_rank = 0  # 0=OK, 1=WARNING, 2=CRITICAL

        if ks_p < self.ks_alpha:
            alerts.append(
                f"KS test detected statistically significant distribution shift (D={ks_stat:.4f}, p={ks_p:.5f} < {self.ks_alpha})."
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
