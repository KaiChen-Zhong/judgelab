"""Tests for 3-Tier Cascade, HITL Queue + Label Studio I/O, Drift Monitor, Gate, and AgentBench Adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from judgelab.cascade.router import CascadeRouter, ConfidenceEstimator, ThresholdOptimizer
from judgelab.datasets import default_project_root, load_golden_set
from judgelab.drift.monitor import DriftMonitor
from judgelab.gate.regression_gate import GatePolicy, JudgeRegressionGate
from judgelab.hitl.queue import HITLQueueService
from judgelab.integrations.agentbench_adapter import CalibratedLLMGrader
from judgelab.metrics.agreement import evaluate_agreement
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.registry import RubricRegistry
from judgelab.storage import JudgeLabStorage


@pytest.mark.asyncio
async def test_cascade_pareto_and_hitl_label_studio(tmp_path: Path) -> None:
    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "cascade.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()
    rubric = await rubrics.get("agent_general_pointwise")

    t1 = providers.get_provider("calibrated-qwen3-8b")
    t2 = providers.get_provider("strong-deepseek-r1")
    samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=100)

    # Self-consistency confidence check
    sc = await ConfidenceEstimator.judge_with_self_consistency(
        t1, samples[0].prompt, samples[0].response_a, k_samples=3, rubric=rubric
    )
    assert 1 <= sc.score <= 5
    assert 0.0 <= sc.confidence <= 1.0

    router = CascadeRouter(t1, t2, tau_tier2=0.62, tau_human=0.45, storage=storage)
    summary, _ = await router.run_batch(samples, rubric=rubric, enqueue_hitl=True)
    assert summary.cost_reduction_pct > 30.0
    assert summary.cascade_cohen_kappa_quadratic > 0.70

    pareto = await ThresholdOptimizer(t1, t2).optimize(samples, rubric=rubric)
    assert any(p.is_pareto_optimal for p in pareto)

    # HITL queue + Label Studio round-trip
    hitl = HITLQueueService(storage)
    pending = await hitl.list_items(status="pending")
    if pending:
        ls_tasks = hitl.export_to_label_studio(pending[:2])
        assert len(ls_tasks) >= 1
        ls_annotated = [
            {
                "id": ls_tasks[0]["id"],
                "annotations": [
                    {"completed_by": "annotator-1", "result": [{"value": {"rating": 4}}]}
                ],
            }
        ]
        imported = await hitl.import_from_label_studio(ls_annotated)
        assert len(imported) == 1
        assert imported[0].status == "resolved"
        assert imported[0].human_score == 4

    # AgentBench-Lite adapter
    grader = CalibratedLLMGrader(router, rubric=rubric)
    res = await grader.grade(samples[0].prompt, samples[0].response_a, task_id="ab-001")
    assert 0.0 <= res["score"] <= 1.0
    assert res["grader"] == "judgelab_calibrated_cascade"


@pytest.mark.asyncio
async def test_drift_monitor_and_regression_gate(tmp_path: Path) -> None:
    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "drift.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()
    rubric = await rubrics.get("agent_general_pointwise")
    samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=120)

    base = providers.get_provider("baseline-uncalibrated")
    strong = providers.get_provider("strong-deepseek-r1")
    drifted = providers.get_provider(
        "strong-deepseek-r1", sim_overrides={"drift_mean_shift": 0.55, "drift_scale_factor": 0.75}
    )

    rep_base, _ = await evaluate_agreement(base, samples, rubric=None, n_bootstrap=150)
    rep_strong, j_strong = await evaluate_agreement(strong, samples, rubric=rubric, n_bootstrap=150)
    rep_drift, j_drift = await evaluate_agreement(drifted, samples, rubric=rubric, n_bootstrap=150)

    mon = DriftMonitor(storage)
    ok_drift = mon.compare(
        "strong-deepseek-r1",
        [j.raw_score for j in j_strong],
        [j.raw_score for j in j_strong],
        baseline_kappa=rep_strong.cohen_kappa_quadratic.value,
        current_kappa=rep_strong.cohen_kappa_quadratic.value,
    )
    assert ok_drift.status == "OK"

    bad_drift = mon.compare(
        "strong-deepseek-r1",
        [j.raw_score for j in j_strong],
        [j.raw_score for j in j_drift],
        baseline_kappa=rep_strong.cohen_kappa_quadratic.value,
        current_kappa=rep_drift.cohen_kappa_quadratic.value,
    )
    assert bad_drift.status in {"WARNING", "CRITICAL"}
    assert bad_drift.ks_p_value < 0.05

    policy = GatePolicy.from_yaml(root / "configs" / "gate_policy.yaml")
    gate = JudgeRegressionGate(policy)
    assert gate.evaluate(rep_base).passed is False
    assert gate.evaluate(rep_strong).passed is True
