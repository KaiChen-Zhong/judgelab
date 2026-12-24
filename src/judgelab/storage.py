"""Async SQLite storage layer for JudgeLab (Rubrics, Experiments, HITL, Drift, Cache, Checkpoints, DLQ, Shadow)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

from judgelab.models import (
    DLQItem,
    DriftReport,
    ExperimentRecord,
    HITLItem,
    RubricSpec,
    RubricStatus,
    ShadowReport,
    utc_now_iso,
)


class JudgeLabStorage:
    """Zero-dependency async SQLite store with WAL concurrency, response cache, checkpoints, and DLQ."""

    def __init__(self, db_path: str | Path = ".judgelab_data/judgelab.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False

    async def init(self) -> None:
        if self._initialized:
            return
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("PRAGMA synchronous=NORMAL;")
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS rubrics (
                    rubric_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (rubric_id, version)
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    run_id TEXT PRIMARY KEY,
                    experiment_type TEXT NOT NULL,
                    judge_name TEXT NOT NULL,
                    rubric_id TEXT,
                    params_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hitl_queue (
                    item_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );

                CREATE TABLE IF NOT EXISTS drift_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    judge_name TEXT NOT NULL,
                    version_tag TEXT NOT NULL,
                    scores_json TEXT NOT NULL,
                    kappa REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drift_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    judge_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    judge_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_checkpoints (
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id)
                );

                CREATE TABLE IF NOT EXISTS dlq_items (
                    dlq_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    judge_name TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    replayed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shadow_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    production_judge TEXT NOT NULL,
                    shadow_judge TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            await db.commit()
        self._initialized = True

    # ------------------------------------------------------------------
    # Response Cache (Content-Addressed)
    # ------------------------------------------------------------------

    async def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        await self.init()
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT payload_json, expires_at FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            )
            row = await cur.fetchone()
            if not row:
                return None
            if row[1] < now:
                await db.execute("DELETE FROM response_cache WHERE cache_key = ?", (cache_key,))
                await db.commit()
                return None
            return json.loads(row[0])

    async def set_cache(
        self, cache_key: str, judge_name: str, payload: dict[str, Any], ttl_seconds: int = 86400
    ) -> None:
        await self.init()
        expires_at = time.time() + ttl_seconds
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO response_cache (cache_key, judge_name, payload_json, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    judge_name,
                    json.dumps(payload, ensure_ascii=False),
                    expires_at,
                    utc_now_iso(),
                ),
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Run Checkpoints (Crash-Safe Resume)
    # ------------------------------------------------------------------

    async def save_checkpoint(self, run_id: str, sample_id: str, payload: dict[str, Any]) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO run_checkpoints (run_id, sample_id, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, sample_id, json.dumps(payload, ensure_ascii=False), utc_now_iso()),
            )
            await db.commit()

    async def load_checkpoints(self, run_id: str) -> dict[str, dict[str, Any]]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT sample_id, payload_json FROM run_checkpoints WHERE run_id = ?",
                (run_id,),
            )
            rows = await cur.fetchall()
            return {r[0]: json.loads(r[1]) for r in rows}

    # ------------------------------------------------------------------
    # Dead Letter Queue (DLQ)
    # ------------------------------------------------------------------

    async def save_dlq(self, item: DLQItem) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO dlq_items (dlq_id, run_id, sample_id, judge_name, item_json, replayed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.dlq_id,
                    item.run_id,
                    item.sample_id,
                    item.judge_name,
                    item.model_dump_json(),
                    1 if item.replayed else 0,
                    item.created_at,
                ),
            )
            await db.commit()

    async def list_dlq(self, limit: int = 100) -> list[DLQItem]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT item_json FROM dlq_items ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            rows = await cur.fetchall()
            return [DLQItem.model_validate_json(r[0]) for r in rows]

    # ------------------------------------------------------------------
    # Shadow Mode Reports
    # ------------------------------------------------------------------

    async def save_shadow_report(self, report: ShadowReport) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO shadow_reports (production_judge, shadow_judge, recommendation, report_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report.production_judge,
                    report.shadow_judge,
                    report.recommendation,
                    report.model_dump_json(),
                    report.created_at,
                ),
            )
            await db.commit()

    async def list_shadow_reports(self, limit: int = 30) -> list[ShadowReport]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT report_json FROM shadow_reports ORDER BY id DESC LIMIT ?", (limit,)
            )
            rows = await cur.fetchall()
            return [ShadowReport.model_validate_json(r[0]) for r in rows]

    # ------------------------------------------------------------------
    # Rubrics
    # ------------------------------------------------------------------

    async def save_rubric(self, rubric: RubricSpec) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO rubrics (rubric_id, version, status, spec_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rubric.rubric_id,
                    rubric.version,
                    rubric.status.value,
                    rubric.model_dump_json(),
                    rubric.created_at,
                ),
            )
            await db.commit()

    async def get_rubric(self, rubric_id: str, version: str | None = None) -> RubricSpec | None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            if version:
                cur = await db.execute(
                    "SELECT spec_json FROM rubrics WHERE rubric_id = ? AND version = ?",
                    (rubric_id, version),
                )
            else:
                cur = await db.execute(
                    "SELECT spec_json FROM rubrics WHERE rubric_id = ? ORDER BY created_at DESC LIMIT 1",
                    (rubric_id,),
                )
            row = await cur.fetchone()
            return RubricSpec.model_validate_json(row[0]) if row else None

    async def list_rubrics(self, status: RubricStatus | None = None) -> list[RubricSpec]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            if status:
                cur = await db.execute(
                    "SELECT spec_json FROM rubrics WHERE status = ? ORDER BY created_at DESC",
                    (status.value,),
                )
            else:
                cur = await db.execute("SELECT spec_json FROM rubrics ORDER BY created_at DESC")
            rows = await cur.fetchall()
            return [RubricSpec.model_validate_json(r[0]) for r in rows]

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------

    async def save_experiment(self, record: ExperimentRecord) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO experiments
                (run_id, experiment_type, judge_name, rubric_id, params_json, metrics_json, artifact_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.experiment_type,
                    record.judge_name,
                    record.rubric_id,
                    json.dumps(record.params, ensure_ascii=False),
                    json.dumps(record.metrics, ensure_ascii=False),
                    json.dumps(record.artifact_json, ensure_ascii=False),
                    record.created_at,
                ),
            )
            await db.commit()

    async def list_experiments(
        self, experiment_type: str | None = None, limit: int = 50
    ) -> list[ExperimentRecord]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            if experiment_type:
                cur = await db.execute(
                    """
                    SELECT run_id, experiment_type, judge_name, rubric_id, params_json, metrics_json, artifact_json, created_at
                    FROM experiments WHERE experiment_type = ? ORDER BY created_at DESC LIMIT ?
                    """,
                    (experiment_type, limit),
                )
            else:
                cur = await db.execute(
                    """
                    SELECT run_id, experiment_type, judge_name, rubric_id, params_json, metrics_json, artifact_json, created_at
                    FROM experiments ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                )
            rows = await cur.fetchall()
            return [
                ExperimentRecord(
                    run_id=r[0],
                    experiment_type=r[1],
                    judge_name=r[2],
                    rubric_id=r[3],
                    params=json.loads(r[4]),
                    metrics=json.loads(r[5]),
                    artifact_json=json.loads(r[6]),
                    created_at=r[7],
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # HITL Queue
    # ------------------------------------------------------------------

    async def enqueue_hitl(self, item: HITLItem) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO hitl_queue (item_id, sample_id, status, item_json, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item.item_id,
                    item.sample_id,
                    item.status,
                    item.model_dump_json(),
                    item.created_at,
                    item.resolved_at,
                ),
            )
            await db.commit()

    async def list_hitl(self, status: str | None = None, limit: int = 100) -> list[HITLItem]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            if status:
                cur = await db.execute(
                    "SELECT item_json FROM hitl_queue WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                )
            else:
                cur = await db.execute(
                    "SELECT item_json FROM hitl_queue ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            rows = await cur.fetchall()
            return [HITLItem.model_validate_json(r[0]) for r in rows]

    async def get_hitl(self, item_id: str) -> HITLItem | None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("SELECT item_json FROM hitl_queue WHERE item_id = ?", (item_id,))
            row = await cur.fetchone()
            return HITLItem.model_validate_json(row[0]) if row else None

    async def resolve_hitl(
        self, item_id: str, human_score: int, reviewer: str, notes: str = ""
    ) -> HITLItem | None:
        item = await self.get_hitl(item_id)
        if not item:
            return None
        item.status = "resolved"
        item.human_score = human_score
        item.reviewer = reviewer
        item.human_notes = notes
        item.resolved_at = utc_now_iso()
        await self.enqueue_hitl(item)
        return item

    # ------------------------------------------------------------------
    # Drift Snapshots & Reports
    # ------------------------------------------------------------------

    async def save_drift_snapshot(
        self, snapshot_id: str, judge_name: str, version_tag: str, scores: list[float], kappa: float
    ) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO drift_snapshots (snapshot_id, judge_name, version_tag, scores_json, kappa, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (snapshot_id, judge_name, version_tag, json.dumps(scores), kappa, utc_now_iso()),
            )
            await db.commit()

    async def get_drift_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT snapshot_id, judge_name, version_tag, scores_json, kappa, created_at FROM drift_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            )
            row = await cur.fetchone()
            if not row:
                return None
            return {
                "snapshot_id": row[0],
                "judge_name": row[1],
                "version_tag": row[2],
                "scores": json.loads(row[3]),
                "kappa": row[4],
                "created_at": row[5],
            }

    async def save_drift_report(self, report: DriftReport) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO drift_reports (judge_name, status, report_json, created_at) VALUES (?, ?, ?, ?)",
                (report.judge_name, report.status, report.model_dump_json(), report.created_at),
            )
            await db.commit()

    async def list_drift_reports(self, limit: int = 30) -> list[DriftReport]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT report_json FROM drift_reports ORDER BY id DESC LIMIT ?", (limit,)
            )
            rows = await cur.fetchall()
            return [DriftReport.model_validate_json(r[0]) for r in rows]
