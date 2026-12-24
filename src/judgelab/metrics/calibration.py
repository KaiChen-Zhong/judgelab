"""Post-hoc Confidence Calibration (Platt Scaling & Temperature Scaling) to minimize ECE out-of-sample."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize

from judgelab.metrics.agreement import expected_calibration_error
from judgelab.models import CalibrationReport


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 1e-5, 1.0 - 1e-5)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels) ** 2))


class ConfidenceCalibrator:
    """
    Fits Platt Scaling or Temperature Scaling on a calibration (Dev) split
    and calibrates Judge confidences out-of-sample to reduce Expected Calibration Error (ECE).
    """

    def __init__(self, method: Literal["platt_scaling", "temperature_scaling"] = "platt_scaling") -> None:
        self.method = method
        self.a: float = 1.0
        self.b: float = 0.0
        self.temperature: float = 1.0
        self._fitted = False

    def fit(self, confidences: Sequence[float], correctness: Sequence[int | bool]) -> "ConfidenceCalibrator":
        p = np.asarray(confidences, dtype=float)
        y = np.asarray(correctness, dtype=float)
        logits = _logit(p)

        if self.method == "temperature_scaling":
            def nll_temp(params: np.ndarray) -> float:
                t = max(0.05, float(params[0]))
                q = _clip_prob(_sigmoid(logits / t))
                return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

            res = minimize(nll_temp, x0=np.array([1.2]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
            self.temperature = float(res.x[0])
        else:
            def nll_platt(params: np.ndarray) -> float:
                a, b = float(params[0]), float(params[1])
                q = _clip_prob(_sigmoid(a * logits + b))
                # Small L2 regularization prevents overfitting on modest Dev sets
                reg = 1e-3 * ((a - 1.0) ** 2 + b**2)
                return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)) + reg)

            res = minimize(nll_platt, x0=np.array([1.0, 0.0]), method="BFGS")
            self.a = float(res.x[0])
            self.b = float(res.x[1])

        self._fitted = True
        return self

    def transform_one(self, confidence: float) -> float:
        if not self._fitted:
            return float(confidence)
        val = float(self.transform([confidence])[0])
        return round(max(0.01, min(0.99, val)), 4)

    def transform(self, confidences: Sequence[float]) -> list[float]:
        p = np.asarray(confidences, dtype=float)
        if not self._fitted:
            return [round(float(x), 4) for x in p]
        logits = _logit(p)
        if self.method == "temperature_scaling":
            cal = _sigmoid(logits / max(self.temperature, 0.05))
        else:
            cal = _sigmoid(self.a * logits + self.b)
        return [round(float(x), 4) for x in np.clip(cal, 0.01, 0.99)]

    def fit_and_evaluate(
        self,
        fit_conf: Sequence[float],
        fit_correct: Sequence[int | bool],
        eval_conf: Sequence[float],
        eval_correct: Sequence[int | bool],
    ) -> CalibrationReport:
        self.fit(fit_conf, fit_correct)
        raw_p = np.asarray(eval_conf, dtype=float)
        cal_p = np.asarray(self.transform(eval_conf), dtype=float)
        y = np.asarray(eval_correct, dtype=float)

        raw_ece = expected_calibration_error(raw_p, y)
        cal_ece = expected_calibration_error(cal_p, y)
        ece_red = ((raw_ece - cal_ece) / raw_ece * 100.0) if raw_ece > 1e-9 else 0.0

        params = (
            {"temperature": round(self.temperature, 4)}
            if self.method == "temperature_scaling"
            else {"a": round(self.a, 4), "b": round(self.b, 4)}
        )
        return CalibrationReport(
            method=self.method,
            n_fit=len(fit_conf),
            n_eval=len(eval_conf),
            raw_ece=round(raw_ece, 4),
            calibrated_ece=round(cal_ece, 4),
            ece_reduction_pct=round(ece_red, 2),
            raw_brier=round(_brier(raw_p, y), 4),
            calibrated_brier=round(_brier(cal_p, y), 4),
            params=params,
        )


class ScoreScaleCalibrator:
    """
    Stage-2 Out-of-Sample Score Scale Alignment (Ridge-regularized Affine Mapping).
    Fixes systematic harshness/leniency scale shift discovered in live LLM-as-a-Judge runs
    (where strong models have high Spearman rank correlation ρ but shifted mean vs human raters).
    Fit strictly on Dev split and transform held-out Test/production scores!
    """

    def __init__(self, ridge_lambda: float = 0.5, scale_min: int = 1, scale_max: int = 5) -> None:
        self.ridge_lambda = ridge_lambda
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.weights: np.ndarray | None = None

    def _design_matrix(
        self, raw_scores: Sequence[float], holistic_scores: Sequence[float | None] | None = None
    ) -> np.ndarray:
        x1 = np.asarray(raw_scores, dtype=float)
        if holistic_scores is not None and all(h is not None for h in holistic_scores):
            x2 = np.asarray([float(h) for h in holistic_scores], dtype=float)
            return np.column_stack([x1, x2, np.ones_like(x1)])
        return np.column_stack([x1, np.ones_like(x1)])

    def fit(
        self,
        raw_scores: Sequence[float],
        human_scores: Sequence[float],
        holistic_scores: Sequence[float | None] | None = None,
    ) -> "ScoreScaleCalibrator":
        X = self._design_matrix(raw_scores, holistic_scores)
        y = np.asarray(human_scores, dtype=float)
        reg = np.eye(X.shape[1]) * self.ridge_lambda
        reg[-1, -1] = 0.0  # Do not regularize intercept
        self.weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
        return self

    def transform_continuous(
        self,
        raw_scores: Sequence[float],
        holistic_scores: Sequence[float | None] | None = None,
    ) -> list[float]:
        if self.weights is None:
            return [float(x) for x in raw_scores]
        X = self._design_matrix(raw_scores, holistic_scores)
        preds = np.clip(X @ self.weights, float(self.scale_min), float(self.scale_max))
        return [round(float(v), 4) for v in preds]

    def transform_int(
        self,
        raw_scores: Sequence[float],
        holistic_scores: Sequence[float | None] | None = None,
    ) -> list[int]:
        return [
            max(self.scale_min, min(self.scale_max, int(round(v))))
            for v in self.transform_continuous(raw_scores, holistic_scores)
        ]

