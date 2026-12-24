"""Production-hardened FastAPI REST API, Prometheus /metrics, Shadow Mode, DLQ & Web Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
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
from judgelab.metrics.bad_cases import analyze_bad_cases
from judgelab.metrics.calibration import ConfidenceCalibrator
from judgelab.models import GoldenSample, RubricMode, RubricSpec
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.generator import RubricGenerator
from judgelab.rubric.linter import lint_rubric
from judgelab.rubric.registry import RubricRegistry
from judgelab.shadow.runner import ShadowModeRunner
from judgelab.storage import JudgeLabStorage
from judgelab.tracking.prometheus import PrometheusMetrics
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
    limit: int = Field(default=150, ge=10, le=400)
    max_concurrency: int = Field(default=16, ge=1, le=64)
    use_cache: bool = True


class BiasAuditRequest(BaseModel):
    judge_name: str = "calibrated-qwen3-8b"
    escalation_judge: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    limit: int = Field(default=120, ge=10, le=400)
    strategy: Literal["tie", "confidence_weighted", "escalate"] = "escalate"


class CascadeRequest(BaseModel):
    tier1_judge: str = "calibrated-qwen3-8b"
    tier2_judge: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    tau_tier2: float = 0.62
    tau_human: float = 0.42
    limit: int = Field(default=150, ge=10, le=400)


class ShadowRequest(BaseModel):
    production_judge: str = "calibrated-qwen3-8b"
    shadow_judge: str = "strong-deepseek-r1"
    rubric_id: str | None = "agent_general_pointwise"
    pass_threshold: int = Field(default=4, ge=1, le=5)
    limit: int = Field(default=120, ge=20, le=400)


class CalibrateRequest(BaseModel):
    judge_name: str = "calibrated-qwen3-8b"
    rubric_id: str | None = "agent_general_pointwise"
    method: Literal["platt_scaling", "temperature_scaling"] = "platt_scaling"


class HITLResolveRequest(BaseModel):
    human_score: int = Field(ge=1, le=5)
    reviewer: str = "qa-reviewer"
    notes: str = ""


class DriftSimulateRequest(BaseModel):
    judge_name: str = "strong-deepseek-r1"
    drift_mean_shift: float = 0.45
    drift_scale_factor: float = 0.80
    limit: int = Field(default=150, ge=20, le=400)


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
    prom = PrometheusMetrics()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        await storage.init()
        await rubric_registry.sync_from_dir()
        yield

    app = FastAPI(
        title="JudgeLab API",
        description="Production LLM-as-a-Judge Consistency Calibration, Bias Governance, Shadow Rollout & Drift Monitoring",
        version="0.2.0",
        lifespan=_lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        html_path = Path(__file__).parent / "dashboard.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(prom.render_prometheus_text(), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.2.0",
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

    # --- Agreement Evaluation + Telemetry + Bad Cases ---
    @app.post("/api/v1/evaluate")
    async def run_evaluate(req: EvaluateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        report, judgments = await evaluate_agreement(
            provider,
            samples,
            rubric=rubric,
            n_bootstrap=300,
            max_concurrency=req.max_concurrency,
            storage=storage,
            use_cache=req.use_cache,
        )
        prom.set_judge_kappa(req.judge_name, report.cohen_kappa_quadratic.value)
        for j in judgments:
            prom.observe_request(
                req.judge_name, latency_ms=j.latency_ms, cost_usd=j.cost_usd, cache_hit=j.cache_hit
            )
        if report.telemetry.dlq_count:
            for _ in range(report.telemetry.dlq_count):
                prom.observe_request(req.judge_name, dlq=True)

        await tracker.log_run(
            "agreement",
            req.judge_name,
            rubric_id=req.rubric_id,
            params={"limit": req.limit, "max_concurrency": req.max_concurrency},
            metrics={
                "cohen_kappa_quadratic": report.cohen_kappa_quadratic.value,
                "krippendorff_alpha": report.krippendorff_alpha_ordinal.value,
                "spearman_rho": report.spearman_rho.value,
                "ece": report.ece,
                "cache_hit_rate": report.telemetry.cache_hit_rate,
                "parse_failure_rate": report.telemetry.parse_failure_rate,
            },
            artifact=report.model_dump(),
        )
        return report.model_dump()

    @app.post("/api/v1/bad-cases")
    async def run_bad_cases(req: EvaluateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        _, judgments = await evaluate_agreement(
            provider, samples, rubric=rubric, n_bootstrap=100, storage=storage, use_cache=req.use_cache
        )
        summary = analyze_bad_cases(req.judge_name, provider.model_family, samples, judgments)
        return summary.model_dump()

    @app.post("/api/v1/calibrate")
    async def run_calibration(req: CalibrateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        provider = provider_registry.get_provider(req.judge_name)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        dev = load_golden_set(root / "data" / "golden_set_400.jsonl", split="dev")
        test = load_golden_set(root / "data" / "golden_set_400.jsonl", split="test")
        _, dev_j = await evaluate_agreement(provider, dev, rubric=rubric, n_bootstrap=50, storage=storage)
        _, test_j = await evaluate_agreement(provider, test, rubric=rubric, n_bootstrap=50, storage=storage)
        dev_map = {s.sample_id: s.human_score_a for s in dev}
        test_map = {s.sample_id: s.human_score_a for s in test}
        cal = ConfidenceCalibrator(method=req.method)
        rep = cal.fit_and_evaluate(
            [j.confidence for j in dev_j],
            [1 if j.score == dev_map[j.sample_id] else 0 for j in dev_j],
            [j.confidence for j in test_j],
            [1 if j.score == test_map[j.sample_id] else 0 for j in test_j],
        )
        return rep.model_dump()

    # --- Bias Audit (5-Fold OOS Length Debiasing + Concurrent Position & Self-Pref) ---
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
        len_report = await len_auditor.audit(lc_pairs, rubric=rubric, cv_folds=5)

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
                "oos_debiased_length_slope": len_report.debiased_ols_slope_per_1k_chars,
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
        summary, decisions = await router.run_batch(samples, rubric=rubric, enqueue_hitl=True)
        for d in decisions:
            prom.observe_request(req.tier1_judge, cost_usd=d.total_cost_usd, tier=d.final_tier)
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

    # --- Shadow Mode Rollout ---
    @app.post("/api/v1/shadow/run")
    async def run_shadow(req: ShadowRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        prod = provider_registry.get_provider(req.production_judge)
        shadow = provider_registry.get_provider(req.shadow_judge)
        rubric = await rubric_registry.get(req.rubric_id) if req.rubric_id else None
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        runner = ShadowModeRunner(prod, shadow, pass_threshold=req.pass_threshold, storage=storage)
        report = await runner.run(samples, prod_rubric=rubric, shadow_rubric=rubric)
        return report.model_dump()

    @app.get("/api/v1/shadow/reports")
    async def list_shadow_reports() -> list[dict[str, Any]]:
        return [r.model_dump() for r in await storage.list_shadow_reports()]

    # --- DLQ Inspection ---
    @app.get("/api/v1/dlq")
    async def list_dlq(limit: int = 50) -> list[dict[str, Any]]:
        return [d.model_dump() for d in await storage.list_dlq(limit=limit)]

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

    # --- Drift Monitoring (Labeled Golden Set + Unlabeled Online Traffic) ---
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
        base_rep, base_j = await evaluate_agreement(base_prov, samples, rubric=rubric, n_bootstrap=150)
        cur_rep, cur_j = await evaluate_agreement(drifted_prov, samples, rubric=rubric, n_bootstrap=150)
        report = drift_monitor.compare(
            req.judge_name,
            [j.raw_score for j in base_j],
            [j.raw_score for j in cur_j],
            baseline_kappa=base_rep.cohen_kappa_quadratic.value,
            current_kappa=cur_rep.cohen_kappa_quadratic.value,
            baseline_version="v1.0-baseline",
            current_version=f"v1.1-shift({req.drift_mean_shift:+.2f})",
        )
        prom.set_drift_psi(req.judge_name, report.psi)
        await drift_monitor.record_report(report)
        return report.model_dump()

    @app.post("/api/v1/drift/online")
    async def simulate_online_drift(req: DriftSimulateRequest) -> dict[str, Any]:
        await rubric_registry.sync_from_dir()
        rubric = await rubric_registry.get("agent_general_pointwise")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=req.limit)
        base_prov = provider_registry.get_provider(req.judge_name)
        drifted_prov = provider_registry.get_provider(
            req.judge_name,
            sim_overrides={
                "drift_mean_shift": req.drift_mean_shift,
                "drift_scale_factor": req.drift_scale_factor,
                "noise_std": 0.95,
            },
        )
        _, base_j = await evaluate_agreement(base_prov, samples, rubric=rubric, n_bootstrap=50)
        cur_rep, cur_j = await evaluate_agreement(drifted_prov, samples, rubric=rubric, n_bootstrap=50)
        online_rep = drift_monitor.compare_unlabeled_online(
            req.judge_name,
            [j.raw_score for j in base_j],
            [j.raw_score for j in cur_j],
            [j.confidence for j in base_j],
            [j.confidence for j in cur_j],
            escalation_rate_baseline=0.22,
            escalation_rate_online=0.39,
            parse_failure_rate_online=cur_rep.telemetry.parse_failure_rate,
        )
        return online_rep.model_dump()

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
        agreement, _ = await evaluate_agreement(provider, samples, rubric=rubric, n_bootstrap=250)
        gate = JudgeRegressionGate(gate_policy)
        result = gate.evaluate(agreement)
        return result.model_dump()

    @app.get("/api/v1/experiments")
    async def list_experiments(limit: int = 30) -> list[dict[str, Any]]:
        return [r.model_dump() for r in await storage.list_experiments(limit=limit)]

    # --- Real-time Calibrated Scoring Endpoint (for AgentBench-Lite Layer 4 Grader) ---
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
        prom.observe_request(req.tier1_judge, cost_usd=dec.total_cost_usd, tier=dec.final_tier)
        return {
            "score_1_to_5": dec.final_score,
            "score": round((dec.final_score - 1) / 4.0, 4),
            "tier": dec.final_tier,
            "tier1_confidence": dec.tier1_confidence,
            "tier2_confidence": dec.tier2_confidence,
            "escalated_reason": dec.escalated_reason,
            "cost_usd": dec.total_cost_usd,
        }

    return app
