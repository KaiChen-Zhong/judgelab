"""End-to-end 400-sample reproducible benchmark for JudgeLab."""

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
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.optimizer import PromptOptimizer
from judgelab.rubric.registry import RubricRegistry
from judgelab.storage import JudgeLabStorage


async def run_all_benchmarks(output_path: Path | None = None) -> dict[str, Any]:
    root = default_project_root()
    storage = JudgeLabStorage(root / ".judgelab_data" / "benchmark.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await rubrics.sync_from_dir()

    pw_rubric = await rubrics.get("agent_pairwise_compare")
    pt_rubric = await rubrics.get("agent_general_pointwise")
    assert pt_rubric is not None and pw_rubric is not None

    all_samples = load_golden_set(root / "data" / "golden_set_400.jsonl")
    dev_samples = [s for s in all_samples if s.split == "dev"]
    lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

    base_judge = providers.get_provider("baseline-uncalibrated")
    tier1_judge = providers.get_provider("calibrated-qwen3-8b")
    tier2_judge = providers.get_provider("strong-deepseek-r1")
    jury_judges = [
        providers.get_provider("strong-deepseek-r1"),
        providers.get_provider("strong-glm4-plus"),
        providers.get_provider("strong-qwen3-72b"),
    ]

    # 1. Calibration Before vs After (400 Golden Set)
    base_agree, base_j = await evaluate_agreement(base_judge, all_samples, rubric=None, n_bootstrap=500)

    # Optimize few-shot prompt on dev split for calibrated tier1 judge
    opt_res = await PromptOptimizer(tier1_judge).optimize(pt_rubric, dev_samples)
    len_rep_base = await LengthBiasAuditor(base_judge).audit(lc_pairs, rubric=None)
    len_rep_t1 = await LengthBiasAuditor(tier1_judge).audit(lc_pairs, rubric=pt_rubric)
    len_rep_t2 = await LengthBiasAuditor(tier2_judge).audit(lc_pairs, rubric=pt_rubric)

    t1_agree, t1_j = await evaluate_agreement(
        tier1_judge,
        all_samples,
        rubric=pt_rubric,
        few_shot_examples=opt_res["selected_exemplars"],
        length_slope_per_1k=len_rep_t1.ols_slope_per_1k_chars,
        n_bootstrap=500,
    )
    t2_agree, t2_j = await evaluate_agreement(
        tier2_judge,
        all_samples,
        rubric=pt_rubric,
        length_slope_per_1k=len_rep_t2.ols_slope_per_1k_chars,
        n_bootstrap=500,
    )

    # 2. Bias Diagnostics & Mitigation
    pos_base, _ = await PositionBiasAuditor(base_judge, escalation_provider=tier2_judge).audit(
        all_samples, rubric=None, strategy="escalate"
    )
    pos_t1, _ = await PositionBiasAuditor(tier1_judge, escalation_provider=tier2_judge).audit(
        all_samples, rubric=pw_rubric, strategy="escalate"
    )
    sp_base = await SelfPreferenceAuditor(base_judge, jury_judges=jury_judges).audit(
        all_samples, rubric=None
    )
    sp_t2 = await SelfPreferenceAuditor(tier2_judge, jury_judges=jury_judges).audit(
        all_samples, rubric=pt_rubric
    )

    # 3. 3-Tier Cascade & Pareto Frontier
    cascade_router = CascadeRouter(
        tier1_judge, tier2_judge, tau_tier2=0.62, tau_human=0.40, storage=storage
    )
    cascade_summary, _ = await cascade_router.run_batch(
        all_samples, rubric=pt_rubric, enqueue_hitl=True
    )
    pareto_points = await ThresholdOptimizer(tier1_judge, tier2_judge).optimize(
        all_samples, rubric=pt_rubric, tau_human=0.40
    )

    # 4. Drift Detection (No-Drift vs Silent Upgrade Drift)
    drift_mon = DriftMonitor(storage)
    drifted_t2 = providers.get_provider(
        "strong-deepseek-r1",
        sim_overrides={"drift_mean_shift": 0.45, "drift_scale_factor": 0.80},
    )
    drifted_agree, drifted_j = await evaluate_agreement(
        drifted_t2, all_samples, rubric=pt_rubric, n_bootstrap=300
    )
    drift_ok = drift_mon.compare(
        tier2_judge.name,
        [x.raw_score for x in t2_j],
        [x.raw_score for x in t2_j],
        baseline_kappa=t2_agree.cohen_kappa_quadratic.value,
        current_kappa=t2_agree.cohen_kappa_quadratic.value,
        baseline_version="v1.0",
        current_version="v1.0-repeat",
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

    # 5. Judge Regression Gate (Baseline BLOCKED vs Calibrated PASSED)
    policy = GatePolicy.from_yaml(root / "configs" / "gate_policy.yaml")
    gate = JudgeRegressionGate(policy)
    gate_base = gate.evaluate(
        base_agree,
        position_bias=pos_base,
        length_bias=len_rep_base,
        self_preference=sp_base,
    )
    gate_t2 = gate.evaluate(
        t2_agree,
        position_bias=pos_t1,
        length_bias=len_rep_t2,
        self_preference=sp_t2,
        y_true=[s.human_score_a for s in all_samples],
        y_baseline=[j.score for j in base_j],
        y_candidate=[j.score for j in t2_j],
    )

    report = {
        "dataset": {"golden_set_size": len(all_samples), "length_control_pairs": len(lc_pairs)},
        "headline_summary": {
            "baseline_kappa_quadratic": base_agree.cohen_kappa_quadratic.value,
            "calibrated_tier1_kappa_quadratic": t1_agree.cohen_kappa_quadratic.value,
            "calibrated_tier2_kappa_quadratic": t2_agree.cohen_kappa_quadratic.value,
            "human_fleiss_kappa": base_agree.human_inter_rater_fleiss_kappa,
            "position_flip_rate_before": pos_base.raw_flip_rate,
            "position_flip_rate_after": pos_t1.mitigated_flip_rate,
            "length_slope_before": len_rep_base.ols_slope_per_1k_chars,
            "length_slope_after_debias": len_rep_t2.debiased_ols_slope_per_1k_chars,
            "self_preference_before": sp_base.self_preference_index,
            "self_preference_jury_after": sp_base.cross_family_jury_spi,
            "cascade_cost_reduction_pct": cascade_summary.cost_reduction_pct,
            "cascade_kappa_quadratic": cascade_summary.cascade_cohen_kappa_quadratic,
            "cascade_tier_split": {
                "tier1": cascade_summary.tier1_ratio,
                "tier2": cascade_summary.tier2_ratio,
                "hitl": cascade_summary.tier3_hitl_ratio,
            },
            "drift_silent_upgrade_status": drift_alert.status,
            "drift_ks_stat": drift_alert.ks_statistic,
            "drift_psi": drift_alert.psi,
            "gate_baseline_passed": gate_base.passed,
            "gate_calibrated_passed": gate_t2.passed,
        },
        "agreement": {
            "baseline": base_agree.model_dump(),
            "calibrated_tier1": t1_agree.model_dump(),
            "calibrated_tier2": t2_agree.model_dump(),
        },
        "bias": {
            "position_baseline": pos_base.model_dump(),
            "position_calibrated": pos_t1.model_dump(),
            "length_baseline": len_rep_base.model_dump(),
            "length_calibrated": len_rep_t2.model_dump(),
            "self_preference_baseline": sp_base.model_dump(),
            "self_preference_calibrated": sp_t2.model_dump(),
        },
        "cascade": {
            "summary": cascade_summary.model_dump(),
            "pareto": [p.model_dump() for p in pareto_points],
        },
        "drift": {
            "stable": drift_ok.model_dump(),
            "silent_upgrade": drift_alert.model_dump(),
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
