"""End-to-end 400-sample production-hardened benchmark for JudgeLab v0.2."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from judgelab.bias.length import LengthBiasAuditor
from judgelab.bias.position import PositionBiasAuditor
from judgelab.bias.self_preference import SelfPreferenceAuditor
from judgelab.cascade.router import CascadeRouter, ThresholdOptimizer
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.drift.monitor import DriftMonitor
from judgelab.gate.regression_gate import GatePolicy, JudgeRegressionGate
from judgelab.metrics.agreement import evaluate_agreement
from judgelab.metrics.bad_cases import analyze_bad_cases, render_bad_case_markdown
from judgelab.metrics.calibration import ConfidenceCalibrator
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.optimizer import PromptOptimizer
from judgelab.rubric.registry import RubricRegistry
from judgelab.shadow.runner import ShadowModeRunner
from judgelab.storage import JudgeLabStorage


async def run_all_benchmarks(output_path: Path | None = None) -> dict[str, Any]:
    root = default_project_root()
    db_file = root / ".judgelab_data" / "benchmark_v2.db"
    if db_file.exists():
        db_file.unlink()
    storage = JudgeLabStorage(db_file)
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()

    pw_rubric = await rubrics.get("agent_pairwise_compare")
    pt_rubric = await rubrics.get("agent_general_pointwise")
    assert pt_rubric is not None and pw_rubric is not None

    all_samples = load_golden_set(root / "data" / "golden_set_400.jsonl")
    dev_samples = [s for s in all_samples if s.split == "dev"]
    test_samples = [s for s in all_samples if s.split == "test"]
    lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

    base_judge = providers.get_provider("baseline-uncalibrated")
    tier1_judge = providers.get_provider("calibrated-qwen3-8b")
    tier2_judge = providers.get_provider("strong-deepseek-r1")
    jury_judges = [
        providers.get_provider("strong-deepseek-r1"),
        providers.get_provider("strong-glm4-plus"),
        providers.get_provider("strong-qwen3-72b"),
    ]

    # 1. Calibration Before vs After (400 Golden Set, concurrent with DLQ tracking)
    base_agree, base_j = await evaluate_agreement(
        base_judge, all_samples, rubric=None, n_bootstrap=500, storage=storage
    )

    opt_res = await PromptOptimizer(tier1_judge).optimize(pt_rubric, dev_samples)
    len_rep_base = await LengthBiasAuditor(base_judge).audit(lc_pairs, rubric=None, cv_folds=5)
    len_rep_t1 = await LengthBiasAuditor(tier1_judge).audit(lc_pairs, rubric=pt_rubric, cv_folds=5)
    len_rep_t2 = await LengthBiasAuditor(tier2_judge).audit(lc_pairs, rubric=pt_rubric, cv_folds=5)

    t1_agree, t1_j = await evaluate_agreement(
        tier1_judge,
        all_samples,
        rubric=pt_rubric,
        few_shot_examples=opt_res["selected_exemplars"],
        length_slope_per_1k=len_rep_t1.ols_slope_per_1k_chars,
        n_bootstrap=500,
        storage=storage,
        use_cache=True,
    )
    # Run cached replay pass to verify content-addressed cache hit rate
    t1_cached_rep, _ = await evaluate_agreement(
        tier1_judge,
        all_samples[:50],
        rubric=pt_rubric,
        few_shot_examples=opt_res["selected_exemplars"],
        length_slope_per_1k=len_rep_t1.ols_slope_per_1k_chars,
        n_bootstrap=100,
        storage=storage,
        use_cache=True,
    )

    t2_agree, t2_j = await evaluate_agreement(
        tier2_judge,
        all_samples,
        rubric=pt_rubric,
        length_slope_per_1k=len_rep_t2.ols_slope_per_1k_chars,
        n_bootstrap=500,
        storage=storage,
    )

    # 2. Post-hoc Confidence Calibration (Platt Scaling fit on Dev, evaluated OOS on Test)
    dev_map = {s.sample_id: s.human_score_a for s in dev_samples}
    test_map = {s.sample_id: s.human_score_a for s in test_samples}
    t1_dev_j = [j for j in t1_j if j.sample_id in dev_map]
    t1_test_j = [j for j in t1_j if j.sample_id in test_map]
    cal_report = ConfidenceCalibrator(method="platt_scaling").fit_and_evaluate(
        [j.confidence for j in t1_dev_j],
        [1 if j.score == dev_map[j.sample_id] else 0 for j in t1_dev_j],
        [j.confidence for j in t1_test_j],
        [1 if j.score == test_map[j.sample_id] else 0 for j in t1_test_j],
    )

    # 3. Bias Diagnostics & Mitigation (Dual-Order Position, 5-Fold OOS Length, Cross-Family Jury)
    pos_base, _ = await PositionBiasAuditor(base_judge, escalation_provider=tier2_judge).audit(
        all_samples, rubric=None, strategy="escalate"
    )
    pos_t2, _ = await PositionBiasAuditor(
        tier2_judge, escalation_provider=providers.get_provider("strong-qwen3-72b")
    ).audit(all_samples, rubric=pw_rubric, strategy="escalate")
    sp_base = await SelfPreferenceAuditor(base_judge, jury_judges=jury_judges).audit(
        all_samples, rubric=None
    )
    sp_t2 = await SelfPreferenceAuditor(tier2_judge, jury_judges=jury_judges).audit(
        all_samples, rubric=pt_rubric
    )

    # 4. 3-Tier Cascade & Out-of-Sample Pareto Threshold Selection (fit on Dev, evaluate on Test!)
    pareto_dev = await ThresholdOptimizer(tier1_judge, tier2_judge).optimize(
        dev_samples, rubric=pt_rubric, tau_tier2_grid=(0.32, 0.40, 0.48, 0.56, 0.64, 0.72), tau_human=0.40
    )
    # Pick Pareto-optimal threshold maximizing cost reduction while maintaining strong κ on Dev
    optimal_dev = max(
        [p for p in pareto_dev if p.is_pareto_optimal and p.cohen_kappa_quadratic >= 0.85] or pareto_dev,
        key=lambda p: p.cost_reduction_pct,
    )
    cascade_router = CascadeRouter(
        tier1_judge,
        tier2_judge,
        tau_tier2=optimal_dev.tau_tier2,
        tau_human=0.40,
        storage=storage,
    )
    cascade_summary, _ = await cascade_router.run_batch(
        test_samples, rubric=pt_rubric, enqueue_hitl=True
    )
    pareto_points = await ThresholdOptimizer(tier1_judge, tier2_judge).optimize(
        test_samples, rubric=pt_rubric, tau_tier2_grid=(0.32, 0.40, 0.48, 0.56, 0.64, 0.72), tau_human=0.40
    )

    # 5. Shadow Mode Canary Rollout (Prod Tier-1 -> Candidate Tier-2)
    shadow_report = await ShadowModeRunner(
        tier1_judge, tier2_judge, pass_threshold=4, storage=storage
    ).run(all_samples[:200], prod_rubric=pt_rubric, shadow_rubric=pt_rubric)

    # 6. Drift Detection (Labeled Golden-Set + Unlabeled Online Traffic)
    drift_mon = DriftMonitor(storage)
    drifted_t2 = providers.get_provider(
        "strong-deepseek-r1",
        sim_overrides={"drift_mean_shift": 0.45, "drift_scale_factor": 0.80, "noise_std": 0.85},
    )
    drifted_agree, drifted_j = await evaluate_agreement(
        drifted_t2, all_samples, rubric=pt_rubric, n_bootstrap=200
    )
    drift_alert = drift_mon.compare(
        tier2_judge.name,
        [x.raw_score for x in t2_j],
        [x.raw_score for x in drifted_j],
        baseline_kappa=t2_agree.cohen_kappa_quadratic.value,
        current_kappa=drifted_agree.cohen_kappa_quadratic.value,
        baseline_version="v1.0",
        current_version="v1.1-silent-upgrade",
    )
    online_drift = drift_mon.compare_unlabeled_online(
        tier2_judge.name,
        [x.raw_score for x in t2_j],
        [x.raw_score for x in drifted_j],
        [x.confidence for x in t2_j],
        [x.confidence for x in drifted_j],
        escalation_rate_baseline=0.24,
        escalation_rate_online=0.41,
        parse_failure_rate_online=drifted_agree.telemetry.parse_failure_rate,
    )

    # 7. Bad Case Root-Cause Post-Mortem Markdown
    bc_base = analyze_bad_cases(base_judge.name, base_judge.model_family, all_samples, base_j)
    bc_t2 = analyze_bad_cases(tier2_judge.name, tier2_judge.model_family, all_samples, t2_j)
    render_bad_case_markdown(
        bc_base, bc_t2, output_path=root / "benchmarks" / "results" / "bad_case_analysis.md"
    )

    # 8. Judge Regression Gate (Baseline BLOCKED vs Calibrated PASSED)
    policy = GatePolicy.from_yaml(root / "configs" / "gate_policy.yaml")
    gate = JudgeRegressionGate(policy)
    gate_base = gate.evaluate(
        base_agree, position_bias=pos_base, length_bias=len_rep_base, self_preference=sp_base
    )

    # Align valid shared samples for paired bootstrap comparison
    b_map = {j.sample_id: j.score for j in base_j}
    t2_map = {j.sample_id: j.score for j in t2_j}
    shared = [s for s in all_samples if s.sample_id in b_map and s.sample_id in t2_map]
    gate_t2 = gate.evaluate(
        t2_agree,
        position_bias=pos_t2,
        length_bias=len_rep_t2,
        self_preference=sp_t2,
        y_true=[s.human_score_a for s in shared],
        y_baseline=[b_map[s.sample_id] for s in shared],
        y_candidate=[t2_map[s.sample_id] for s in shared],
    )

    report = {
        "dataset": {"golden_set_size": len(all_samples), "length_control_pairs": len(lc_pairs)},
        "headline_summary": {
            "human_quadratic_kappa_ceiling": base_agree.human_quadratic_kappa_ceiling,
            "human_fleiss_kappa": base_agree.human_inter_rater_fleiss_kappa,
            "baseline_kappa_quadratic": base_agree.cohen_kappa_quadratic.value,
            "calibrated_tier1_kappa_quadratic": t1_agree.cohen_kappa_quadratic.value,
            "calibrated_tier2_kappa_quadratic": t2_agree.cohen_kappa_quadratic.value,
            "baseline_parse_failure_rate": base_agree.telemetry.parse_failure_rate,
            "calibrated_t2_parse_failure_rate": t2_agree.telemetry.parse_failure_rate,
            "cache_replay_hit_rate": t1_cached_rep.telemetry.cache_hit_rate,
            "platt_ece_before": cal_report.raw_ece,
            "platt_ece_after": cal_report.calibrated_ece,
            "platt_ece_reduction_pct": cal_report.ece_reduction_pct,
            "position_flip_rate_before": pos_base.raw_flip_rate,
            "position_flip_rate_after": pos_t2.mitigated_flip_rate,
            "length_slope_before": len_rep_base.ols_slope_per_1k_chars,
            "length_slope_after_5fold_oos": len_rep_t2.debiased_ols_slope_per_1k_chars,
            "self_preference_before": sp_base.self_preference_index,
            "self_preference_jury_after": sp_base.cross_family_jury_spi,
            "cascade_cost_reduction_pct": cascade_summary.cost_reduction_pct,
            "cascade_kappa_quadratic": cascade_summary.cascade_cohen_kappa_quadratic,
            "cascade_tier_split": {
                "tier1": cascade_summary.tier1_ratio,
                "tier2": cascade_summary.tier2_ratio,
                "hitl": cascade_summary.tier3_hitl_ratio,
            },
            "shadow_recommendation": shadow_report.recommendation,
            "shadow_gate_flip_rate": shadow_report.gate_flip_rate,
            "drift_silent_upgrade_status": drift_alert.status,
            "online_unlabeled_drift_status": online_drift.status,
            "severe_bad_case_rate_before": bc_base.severe_bad_case_rate,
            "severe_bad_case_rate_after": bc_t2.severe_bad_case_rate,
            "gate_baseline_passed": gate_base.passed,
            "gate_calibrated_passed": gate_t2.passed,
        },
        "agreement": {
            "baseline": base_agree.model_dump(),
            "calibrated_tier1": t1_agree.model_dump(),
            "calibrated_tier2": t2_agree.model_dump(),
        },
        "calibration": cal_report.model_dump(),
        "bias": {
            "position_baseline": pos_base.model_dump(),
            "position_calibrated": pos_t2.model_dump(),
            "length_baseline": len_rep_base.model_dump(),
            "length_calibrated": len_rep_t2.model_dump(),
            "self_preference_baseline": sp_base.model_dump(),
            "self_preference_calibrated": sp_t2.model_dump(),
        },
        "cascade": {
            "summary": cascade_summary.model_dump(),
            "pareto": [p.model_dump() for p in pareto_points],
        },
        "shadow": shadow_report.model_dump(),
        "drift": {
            "labeled_silent_upgrade": drift_alert.model_dump(),
            "unlabeled_online": online_drift.model_dump(),
        },
        "bad_cases": {
            "baseline": bc_base.model_dump(),
            "calibrated": bc_t2.model_dump(),
        },
        "gate": {
            "baseline": gate_base.model_dump(),
            "calibrated": gate_t2.model_dump(),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = default_project_root()
    out = root / "benchmarks" / "results" / "full_benchmark_report.json"
    res = asyncio.run(run_all_benchmarks(out))
    print(json.dumps(res["headline_summary"], indent=2, ensure_ascii=False))
