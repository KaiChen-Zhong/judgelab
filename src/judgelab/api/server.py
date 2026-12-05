"""FastAPI REST API & Interactive Web Dashboard for JudgeLab."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from judgelab.bias.length import LengthBiasAuditor
from judgelab.bias.position import PositionBiasAuditor
from judgelab.bias.self_preference import SelfPreferenceAuditor
from judgelab.cascade.router import CascadeRouter, ThresholdOptimizer
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.drift.monitor import DriftMonitor
from judgelab.gate.regression_gate import GatePolicy, JudgeRegressionGate
from judgelab.hitl.queue import HITLQueueService
from judgelab.metrics.agreement import evaluate_agreement
from judgelab.models import GoldenSample, RubricMode, RubricSpec
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.generator import RubricGenerator
from judgelab.rubric.linter import lint_rubric
from judgelab.rubric.registry import RubricRegistry
from judgelab.storage import JudgeLabStorage
from judgelab.tracking.tracker import ExperimentTracker


class GenerateRubricRequest(BaseModel):
    task_description: str
    rubric_id: str | None = None
    task_type: str = "agent_general"
    mode: RubricMode = RubricMode.POINTWISE
    judge_name: str = "strong-deepseek-r1"


class ApproveRubricRequest(BaseModel):
    approver: str = "qa-lead"


class EvaluateRequest(BaseModel):
    judge_name: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    limit: int = Field(default=120, ge=10, le=400)


class BiasAuditRequest(BaseModel):
    judge_name: str = "calibrated-qwen3-8b"
    escalation_judge: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    limit: int = Field(default=100, ge=10, le=400)
    strategy: Literal["tie", "confidence_weighted", "escalate"] = "escalate"


class CascadeRequest(BaseModel):
    tier1_judge: str = "calibrated-qwen3-8b"
    tier2_judge: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    tau_tier2: float = 0.62
    tau_human: float = 0.40
    limit: int = Field(default=120, ge=10, le=400)


class HITLResolveRequest(BaseModel):
    human_score: int = Field(ge=1, le=5)
    reviewer: str = "qa-reviewer"
    notes: str = ""


class DriftSimulateRequest(BaseModel):
    judge_name: str = "strong-deepseek-r1"
    drift_mean_shift: float = 0.45
    drift_scale_factor: float = 0.80
    limit: int = Field(default=120, ge=20, le=400)


class ScoreRequest(BaseModel):
    prompt: str
    response: str
    rubric_id: str = "agent_general_pointwise"
    candidate_family: str = "unknown"
    high_stakes: bool = False
    tier1_judge: str = "calibrated-qwen3-8b"
    tier2_judge: str = "strong-deepseek-r1"


def create_app(
    *,
    root_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    root = Path(root_dir) if root_dir else default_project_root()
    storage = JudgeLabStorage(db_path or (root / ".judgelab_data" / "judgelab.db"))
    provider_registry = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubric_registry = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    hitl_service = HITLQueueService(storage)
    drift_monitor = DriftMonitor(storage)
    tracker = ExperimentTracker(storage)
    gate_policy = GatePolicy.from_yaml(root / "configs" / "gate_policy.yaml")

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        await storage.init()
        await rubric_registry.sync_from_dir()
        yield

    app = FastAPI(
        title="JudgeLab API",
        description="LLM-as-a-Judge Consistency Calibration, Bias Governance & Drift Monitoring Platform",
        version="0.1.0",
        lifespan=_lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        html_path = Path(__file__).parent / "dashboard.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "judges": [p.name for p in provider_registry.list_profiles()],
        }

    @app.get("/api/v1/judges")
    async def list_judges() -> list[dict[str, Any]]:
        return [p.model_dump() for p in provider_registry.list_profiles()]

    # --- Rubrics ---
    @app.get("/api/v1/rubrics")
    async def list_rubrics() -> list[dict[str, Any]]:
        await rubric_registry.sync_from_dir()
        return [r.model_dump() for r in await rubric_registry.list_all()]

    @app.post("/api/v1/rubrics/generate")
    async def generate_rubric(req: GenerateRubricRequest) -> dict[str, Any]:
        provider = provider_registry.get_provider(req.judge_name)
        gen = RubricGenerator(provider)
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", split="dev", limit=5)
        spec, lint = await gen.generate(
            req.task_description,
            rubric_id=req.rubric_id,
            task_type=req.task_type,
            mode=req.mode,
            examples=[s.model_dump() for s in samples],
        )
        await rubric_registry.register(spec)
        return {"rubric": spec.model_dump(), "lint": lint.model_dump()}

    @app.post("/api/v1/rubrics/{rubric_id}/{version}/approve")
    async def approve_rubric(
        rubric_id: str, version: str, req: ApproveRubricRequest
    ) -> dict[str, Any]:
        try:
            updated = await rubric_registry.approve(rubric_id, version, req.approver)
            return updated.model_dump()
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/rubrics/lint")
    async def lint_rubric_endpoint(spec: RubricSpec) -> dict[str, Any]:
        return lint_rubric(spec).model_dump()

    # --- Agreement Evaluation ---
    @app.post("/api/v1/evaluate")
    async def run_evaluate(req: EvaluateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        report, _ = await evaluate_agreement(provider, samples, rubric=rubric, n_bootstrap=300)
        await tracker.log_run(
            "agreement",
            req.judge_name,
            rubric_id=req.rubric_id,
            params={"limit": req.limit},
            metrics={
                "cohen_kappa_quadratic": report.cohen_kappa_quadratic.value,
                "krippendorff_alpha": report.krippendorff_alpha_ordinal.value,
                "spearman_rho": report.spearman_rho.value,
                "ece": report.ece,
            },
            artifact=report.model_dump(),
        )
        return report.model_dump()

    # --- Bias Audit ---
    @app.post("/api/v1/bias/audit")
    async def run_bias_audit(req: BiasAuditRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        esc = provider_registry.get_provider(req.escalation_judge)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

        pos_auditor = PositionBiasAuditor(provider, escalation_provider=esc)
        pos_report, _ = await pos_auditor.audit(samples, rubric=rubric, strategy=req.strategy)

        len_auditor = LengthBiasAuditor(provider)
        len_report = await len_auditor.audit(lc_pairs, rubric=rubric)

        jury = [
            provider_registry.get_provider("strong-deepseek-r1"),
            provider_registry.get_provider("strong-glm4-plus"),
            provider_registry.get_provider("strong-qwen3-72b"),
        ]
        sp_auditor = SelfPreferenceAuditor(provider, jury_judges=jury)
        sp_report = await sp_auditor.audit(samples, rubric=rubric)

        payload = {
            "position_bias": pos_report.model_dump(),
            "length_bias": len_report.model_dump(),
            "self_preference": sp_report.model_dump(),
        }
        await tracker.log_run(
            "bias_audit",
            req.judge_name,
            rubric_id=req.rubric_id,
            metrics={
                "raw_flip_rate": pos_report.raw_flip_rate,
                "mitigated_flip_rate": pos_report.mitigated_flip_rate,
                "length_slope": len_report.ols_slope_per_1k_chars,
                "self_preference_index": sp_report.self_preference_index,
            },
            artifact=payload,
        )
        return payload

    # --- Cascade & Pareto ---
    @app.post("/api/v1/cascade/run")
    async def run_cascade(req: CascadeRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        t1 = provider_registry.get_provider(req.tier1_judge)
        t2 = provider_registry.get_provider(req.tier2_judge)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        router = CascadeRouter(
            t1, t2, tau_tier2=req.tau_tier2, tau_human=req.tau_human, storage=storage
        )
        summary, _ = await router.run_batch(samples, rubric=rubric, enqueue_hitl=True)
        opt = ThresholdOptimizer(t1, t2)
        pareto = await opt.optimize(samples, rubric=rubric, tau_human=req.tau_human)
        payload = {
            "summary": summary.model_dump(),
            "pareto": [p.model_dump() for p in pareto],
        }
        await tracker.log_run(
            "cascade",
            f"{req.tier1_judge}->{req.tier2_judge}",
            rubric_id=req.rubric_id,
            metrics={
                "cost_reduction_pct": summary.cost_reduction_pct,
                "cascade_kappa": summary.cascade_cohen_kappa_quadratic,
                "tier1_ratio": summary.tier1_ratio,
            },
            artifact=payload,
        )
        return payload

    # --- HITL Queue ---
    @app.get("/api/v1/hitl/queue")
    async def list_hitl(status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        items = await hitl_service.list_items(status=status, limit=limit)
        return [i.model_dump() for i in items]

    @app.post("/api/v1/hitl/{item_id}/resolve")
    async def resolve_hitl(item_id: str, req: HITLResolveRequest) -> dict[str, Any]:
        try:
            item = await hitl_service.adjudicate(
                item_id,
                req.human_score,
                req.reviewer,
                req.notes,
                feedback_golden_path=root / ".judgelab_data" / "hitl_feedback.jsonl",
            )
            return item.model_dump()
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/v1/hitl/export/label-studio")
    async def export_label_studio() -> list[dict[str, Any]]:
        pending = await hitl_service.list_items(status="pending", limit=100)
        return hitl_service.export_to_label_studio(pending)

    # --- Drift Monitoring ---
    @app.post("/api/v1/drift/simulate")
    async def simulate_drift(req: DriftSimulateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        rubric = await rubric_registry.get("agent_general_pointwise")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        base_prov = provider_registry.get_provider(req.judge_name)
        drifted_prov = provider_registry.get_provider(
            req.judge_name,
            sim_overrides={
                "drift_mean_shift": req.drift_mean_shift,
                "drift_scale_factor": req.drift_scale_factor,
            },
        )
        base_rep, base_j = await evaluate_agreement(base_prov, samples, rubric=rubric, n_bootstrap=200)
        cur_rep, cur_j = await evaluate_agreement(drifted_prov, samples, rubric=rubric, n_bootstrap=200)
        report = drift_monitor.compare(
            req.judge_name,
            [j.raw_score for j in base_j],
            [j.raw_score for j in cur_j],
            baseline_kappa=base_rep.cohen_kappa_quadratic.value,
            current_kappa=cur_rep.cohen_kappa_quadratic.value,
            baseline_version="v1.0-baseline",
            current_version=f"v1.1-shift({req.drift_mean_shift:+.2f})",
        )
        await drift_monitor.record_report(report)
        return report.model_dump()

    @app.get("/api/v1/drift/reports")
    async def list_drift_reports() -> list[dict[str, Any]]:
        return [r.model_dump() for r in await storage.list_drift_reports()]

    # --- Gate & Experiments ---
    @app.post("/api/v1/gate/check")
    async def check_gate(req: EvaluateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        agreement, _ = await evaluate_agreement(provider, samples, rubric=rubric, n_bootstrap=300)
        gate = JudgeRegressionGate(gate_policy)
        result = gate.evaluate(agreement)
        return result.model_dump()

    @app.get("/api/v1/experiments")
    async def list_experiments(limit: int = 30) -> list[dict[str, Any]]:
        return [r.model_dump() for r in await storage.list_experiments(limit=limit)]

    # --- Real-time Calibrated Scoring Endpoint (for AgentBench-Lite integration) ---
    @app.post("/api/v1/judge/score")
    async def judge_score(req: ScoreRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        rubric = await rubric_registry.get(req.rubric_id)
        t1 = provider_registry.get_provider(req.tier1_judge)
        t2 = provider_registry.get_provider(req.tier2_judge)
        router = CascadeRouter(t1, t2, storage=storage)
        sample = GoldenSample(
            sample_id="live-req",
            domain="agent_trajectory",
            prompt=req.prompt,
            response_a=req.response,
            model_family_a=req.candidate_family,
            human_score_a=3,
            high_stakes=req.high_stakes,
        )
        dec = await router.judge_single(sample, rubric=rubric, simulate_human_on_tier3=False)
        return {
            "score_1_to_5": dec.final_score,
            "score": round((dec.final_score - 1) / 4.0, 4),
            "tier": dec.final_tier,
            "tier1_confidence": dec.tier1_confidence,
            "tier2_confidence": dec.tier2_confidence,
            "cost_usd": dec.total_cost_usd,
        }

    return app
