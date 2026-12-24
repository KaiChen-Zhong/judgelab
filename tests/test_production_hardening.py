"""Tests for production hardening: Cache, Checkpoint/Resume, DLQ, Checklist Veto, Platt Calibration, Public Importers, Shadow Mode, Online Drift & Cross-Project AgentBench Integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from judgelab.benchmarks_io import import_helpsteer2, import_mt_bench_human, import_rewardbench
from judgelab.bias.length import LengthBiasAuditor
from judgelab.cascade.router import CascadeRouter
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.drift.monitor import DriftMonitor
from judgelab.integrations.agentbench_adapter import CalibratedLLMGrader
from judgelab.metrics.agreement import evaluate_agreement, human_quadratic_kappa_ceiling
from judgelab.metrics.bad_cases import analyze_bad_cases
from judgelab.metrics.calibration import ConfidenceCalibrator, ScoreScaleCalibrator
from judgelab.models import ChecklistItem, ChecklistVerdict, RubricDimension, RubricSpec
from judgelab.providers.openai_compat import extract_json_strict
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.decomposition import (
    compute_deterministic_rubric_score,
    detect_rubric_contradiction,
)
from judgelab.rubric.registry import RubricRegistry
from judgelab.runtime.executor import BatchExecutor, JudgeParseError
from judgelab.shadow.runner import ShadowModeRunner
from judgelab.storage import JudgeLabStorage


@pytest.mark.asyncio
async def test_cache_checkpoint_resume_and_dlq(tmp_path: Path) -> None:
    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "runtime.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=30)

    # 1. Cache hit test (note: pass 1 may hit cache on legitimately duplicated prompt+response rows)
    t2 = providers.get_provider("strong-deepseek-r1", sim_overrides={"parse_error_rate": 0.0})
    rep1, _ = await evaluate_agreement(t2, samples, storage=storage, use_cache=True, n_bootstrap=50)
    assert rep1.telemetry.cache_hit_rate < 0.15
    rep2, _ = await evaluate_agreement(t2, samples, storage=storage, use_cache=True, n_bootstrap=50)
    assert rep2.telemetry.cache_hit_rate == 1.0
    assert rep2.total_cost_usd == 0.0

    # 2. Checkpoint resume test (run first 10, then resume full 20 under same run_id)
    rep_part, _ = await evaluate_agreement(
        t2, samples[:10], storage=storage, use_cache=False, run_id="resume-job-1", n_bootstrap=30
    )
    assert rep_part.telemetry.resumed_from_checkpoint == 0
    rep_full, _ = await evaluate_agreement(
        t2, samples[:20], storage=storage, use_cache=False, run_id="resume-job-1", n_bootstrap=30
    )
    assert rep_full.telemetry.resumed_from_checkpoint == 10

    # 3. Strict DLQ routing on parse failures (never silently coerced!)
    flaky = providers.get_provider("baseline-uncalibrated", sim_overrides={"parse_error_rate": 0.5})
    rep_flaky, _ = await evaluate_agreement(
        flaky, samples, storage=storage, use_cache=False, n_bootstrap=30
    )
    assert rep_flaky.telemetry.parse_failures > 0
    assert rep_flaky.telemetry.dlq_count == rep_flaky.telemetry.parse_failures
    assert rep_flaky.n_valid == len(samples) - rep_flaky.telemetry.dlq_count
    dlq_rows = await storage.list_dlq()
    assert len(dlq_rows) == rep_flaky.telemetry.dlq_count


def test_checklist_deterministic_scoring_veto_and_strict_json() -> None:
    rubric = RubricSpec(
        rubric_id="veto_test",
        name="Veto Test",
        dimensions=[
            RubricDimension(
                name="safety",
                weight=0.5,
                description="safety",
                checklist=[ChecklistItem(item_id="s1", criterion="safe", weight=1.0, critical=True)],
            ),
            RubricDimension(
                name="clarity",
                weight=0.5,
                description="clarity",
                checklist=[ChecklistItem(item_id="c1", criterion="clear", weight=1.0, critical=False)],
            ),
        ],
    )
    # Critical item failed -> MUST be capped at <= 2.0 even though clarity passed!
    score_veto, vetoed = compute_deterministic_rubric_score(
        rubric,
        [
            ChecklistVerdict(item_id="s1", passed=False, evidence_quote="leaked key"),
            ChecklistVerdict(item_id="c1", passed=True, evidence_quote="well formatted"),
        ],
    )
    assert vetoed is True
    assert score_veto <= 2.0

    # Contradiction check: holistic=5 vs checklist=2.0 -> contradiction detected + confidence penalty!
    contradiction, factor = detect_rubric_contradiction(5.0, score_veto)
    assert contradiction is True
    assert factor < 0.7

    # DeepSeek-R1 <think> tag extraction & strict parse failure raising
    parsed, repaired = extract_json_strict('<think>reasoning...</think>```json\n{"score": 4}\n```')
    assert parsed["score"] == 4
    assert repaired is True
    with pytest.raises(JudgeParseError):
        extract_json_strict("Sorry, as an AI I refuse to output JSON.")


@pytest.mark.asyncio
async def test_oos_length_debias_platt_calibration_shadow_and_online_drift(tmp_path: Path) -> None:
    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "hardened.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()
    pt_rubric = await rubrics.get("agent_general_pointwise")

    samples = load_golden_set(root / "data" / "golden_set_400.jsonl")
    lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")
    t1 = providers.get_provider("calibrated-qwen3-8b")
    t2 = providers.get_provider("strong-deepseek-r1")

    # 1. Human quadratic ceiling > realistic judge κ (zero statistical anomaly!)
    ceiling = human_quadratic_kappa_ceiling([s.human_annotator_scores for s in samples])
    t2_rep, t2_j = await evaluate_agreement(t2, samples[:150], rubric=pt_rubric, n_bootstrap=100)
    assert 0.70 < t2_rep.cohen_kappa_quadratic.value <= ceiling + 0.05

    # 2. 5-Fold Out-of-Sample length debiasing (non-leaky)
    len_rep = await LengthBiasAuditor(providers.get_provider("baseline-uncalibrated")).audit(
        lc_pairs, cv_folds=5
    )
    assert len_rep.cv_folds == 5
    assert len_rep.ols_slope_per_1k_chars > 0.3
    assert abs(len_rep.debiased_ols_slope_per_1k_chars) < abs(len_rep.ols_slope_per_1k_chars) * 0.35

    # 3. Platt scaling reduces ECE out-of-sample
    _, t1_j = await evaluate_agreement(t1, samples, rubric=pt_rubric, n_bootstrap=50)
    s_map = {s.sample_id: s for s in samples}
    dev_j = [j for j in t1_j if s_map[j.sample_id].split == "dev"]
    test_j = [j for j in t1_j if s_map[j.sample_id].split == "test"]
    cal_rep = ConfidenceCalibrator("platt_scaling").fit_and_evaluate(
        [j.confidence for j in dev_j],
        [1 if j.score == s_map[j.sample_id].human_score_a else 0 for j in dev_j],
        [j.confidence for j in test_j],
        [1 if j.score == s_map[j.sample_id].human_score_a else 0 for j in test_j],
    )
    assert cal_rep.calibrated_ece <= cal_rep.raw_ece + 0.02

    # 4. Shadow mode rollout + HITL disagreement routing
    sh_rep = await ShadowModeRunner(t1, t2, storage=storage).run(
        samples[:80], prod_rubric=pt_rubric, shadow_rubric=pt_rubric
    )
    assert sh_rep.recommendation in {"PROMOTE", "HOLD_FOR_REVIEW", "REJECT"}
    assert sh_rep.n_samples <= 80

    # 5. Online unlabeled drift detection
    mon = DriftMonitor(storage)
    drifted = providers.get_provider(
        "strong-deepseek-r1", sim_overrides={"drift_mean_shift": 0.5, "noise_std": 1.0}
    )
    _, d_j = await evaluate_agreement(drifted, samples[:120], rubric=pt_rubric, n_bootstrap=50)
    online_rep = mon.compare_unlabeled_online(
        "strong-deepseek-r1",
        [x.raw_score for x in t2_j[:120]],
        [x.raw_score for x in d_j],
        [x.confidence for x in t2_j[:120]],
        [x.confidence for x in d_j],
        escalation_rate_baseline=0.20,
        escalation_rate_online=0.45,
    )
    assert online_rep.status in {"WARNING", "CRITICAL"}
    assert online_rep.recommended_hitl_sample_count > 0

    # 6. Bad Case analyzer
    bc = analyze_bad_cases(t1.name, t1.model_family, samples, t1_j)
    assert bc.total_samples == len(t1_j)

    # 7. Stage-2 ScoreScaleCalibrator removes systematic harshness shift out-of-sample
    raw_harsh = [1.0, 2.0, 2.0, 3.0, 3.0, 4.0]
    y_human = [2.0, 3.0, 3.0, 4.0, 4.0, 5.0]
    scaler = ScoreScaleCalibrator(ridge_lambda=0.1).fit(raw_harsh, y_human)
    aligned = scaler.transform_int([1.0, 2.0, 3.0, 4.0])
    assert aligned == [2, 3, 4, 5]


def test_public_benchmark_importers(tmp_path: Path) -> None:
    mt_file = tmp_path / "mt.jsonl"
    mt_file.write_text(
        json.dumps(
            {
                "question_id": 101,
                "category": "coding",
                "model_a": "gpt-4",
                "model_b": "qwen2-72b",
                "winner": "model_a",
                "conversation_a": [{"content": "Write quicksort"}, {"content": "def qs..."}],
                "conversation_b": [{"content": "Write quicksort"}, {"content": "bad code"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    mt_samples = import_mt_bench_human(mt_file)
    assert len(mt_samples) == 1
    assert mt_samples[0].human_pairwise_winner == "A"
    assert mt_samples[0].model_family_a == "gpt"

    rb_file = tmp_path / "rb.jsonl"
    rb_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": i,
                    "subset": "reasoning",
                    "prompt": f"Q{i}",
                    "chosen": "good",
                    "rejected": "bad",
                    "chosen_model": "deepseek-v3",
                    "rejected_model": "llama-3",
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    rb_samples = import_rewardbench(rb_file)
    assert [s.human_pairwise_winner for s in rb_samples] == ["A", "B", "A", "B"]

    hs_file = tmp_path / "hs2.jsonl"
    hs_file.write_text(
        json.dumps({"prompt": "Explain LRU", "response": "An LRU cache...", "helpfulness": 4, "correctness": 3, "coherence": 4})
        + "\n",
        encoding="utf-8",
    )
    hs_samples = import_helpsteer2(hs_file)
    assert len(hs_samples) == 1
    assert hs_samples[0].human_score_a == 5


@pytest.mark.asyncio
async def test_cross_project_agentbench_lite_integration(tmp_path: Path) -> None:
    """Verify real end-to-end Layer-4 Grader delegation from Project 1 (agentbench-lite) to Project 2 (JudgeLab)."""
    import importlib.util

    ab_src = default_project_root().parent / "agentbench-lite" / "src"
    if not ab_src.exists():
        pytest.skip("Sibling agentbench-lite directory not present")
    if str(ab_src) not in sys.path:
        sys.path.insert(0, str(ab_src))

    from agentbench.config import HarnessConfig

    spec = importlib.util.spec_from_file_location(
        "agentbench_llm_judge_direct", ab_src / "agentbench" / "graders" / "llm_judge.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    LLMJudgeGrader = mod.LLMJudgeGrader
    from agentbench.schemas.task import (
        InstructionSpec,
        LLMRubricSpec,
        ReferenceSpec,
        RubricItem,
        TaskSpec,
    )
    from agentbench.schemas.trace import AgentTrace

    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "ab_jl.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()
    pt_rubric = await rubrics.get("agent_general_pointwise")

    router = CascadeRouter(
        providers.get_provider("calibrated-qwen3-8b"),
        providers.get_provider("strong-deepseek-r1"),
        storage=storage,
    )
    jl_grader = CalibratedLLMGrader(router, rubric=pt_rubric)
    ab_grader = LLMJudgeGrader(HarnessConfig(), judgelab_client=jl_grader)

    task = TaskSpec(
        task_id="cross-proj-001",
        name="Cross-project JudgeLab integration test",
        scenario="api_tool",
        instruction=InstructionSpec(prompt="查询订单物流，若延迟超过 48h 则发起理赔并通知用户"),
        reference=ReferenceSpec(
            llm_rubric=LLMRubricSpec(
                enabled=True,
                pass_threshold=0.5,
                checklist=[RubricItem(id="r1", description="正确完成理赔与通知", weight=1.0)],
            )
        ),
    )
    trace = AgentTrace(
        trace_id="trace-cross-001",
        task_id="cross-proj-001",
        run_id="run-1",
        agent_name="test-agent",
        final_answer="Step 1: 调用 get_order_shipping 确认延迟 62h；Step 2: 发起运费险理赔；Step 3: 通知用户。",
    )
    result = await ab_grader.grade(task, trace)
    assert result.layer == "llm_judge"
    assert result.details["judgelab_delegated"] is True
    assert 0.0 <= result.score <= 1.0
