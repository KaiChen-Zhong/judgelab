"""Experiment tracking backed by SQLite with optional MLflow mirroring."""

from __future__ import annotations

import os
import uuid
from typing import Any

from judgelab.models import ExperimentRecord
from judgelab.storage import JudgeLabStorage


class ExperimentTracker:
    """Logs JudgeLab calibration, bias, cascade, and drift experiments to SQLite + optional MLflow."""

    def __init__(self, storage: JudgeLabStorage, experiment_name: str = "judgelab") -> None:
        self.storage = storage
        self.experiment_name = experiment_name
        self.mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")

    async def log_run(
        self,
        experiment_type: str,
        judge_name: str,
        *,
        rubric_id: str | None = None,
        params: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        artifact: dict[str, Any] | None = None,
    ) -> ExperimentRecord:
        record = ExperimentRecord(
            run_id=f"run-{uuid.uuid4().hex[:10]}",
            experiment_type=experiment_type,
            judge_name=judge_name,
            rubric_id=rubric_id,
            params=params or {},
            metrics={k: float(v) for k, v in (metrics or {}).items()},
            artifact_json=artifact or {},
        )
        await self.storage.save_experiment(record)
        self._mirror_to_mlflow(record)
        return record

    def _mirror_to_mlflow(self, record: ExperimentRecord) -> None:
        if not self.mlflow_uri:
            return
        try:
            import mlflow  # type: ignore[import-not-found]

            mlflow.set_tracking_uri(self.mlflow_uri)
            mlflow.set_experiment(self.experiment_name)
            with mlflow.start_run(run_name=f"{record.experiment_type}:{record.judge_name}"):
                mlflow.log_params(
                    {
                        "experiment_type": record.experiment_type,
                        "judge_name": record.judge_name,
                        "rubric_id": record.rubric_id or "none",
                        **{k: str(v) for k, v in record.params.items()},
                    }
                )
                if record.metrics:
                    mlflow.log_metrics(record.metrics)
                if record.artifact_json:
                    mlflow.log_dict(record.artifact_json, f"{record.run_id}.json")
        except Exception:
            # Never fail local evaluation if MLflow server is unavailable
            pass
