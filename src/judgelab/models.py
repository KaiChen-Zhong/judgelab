"""Core Pydantic v2 data models for JudgeLab (Production-Hardened)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Rubric Models
# ---------------------------------------------------------------------------


class RubricStatus(str, Enum):
    DRAFT = "draft"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    DEPRECATED = "deprecated"


class RubricMode(str, Enum):
    POINTWISE = "pointwise"
    PAIRWISE = "pairwise"


class ChecklistItem(BaseModel):
    item_id: str
    criterion: str
    weight: float = Field(default=1.0, gt=0.0)
    critical: bool = False


class ChecklistVerdict(BaseModel):
    """Atomic verifiable checklist judgment with direct evidence quote from candidate response."""

    item_id: str
    passed: bool
    evidence_quote: str = ""


class RubricDimension(BaseModel):
    name: str
    weight: float = Field(gt=0.0, le=1.0)
    description: str
    checklist: list[ChecklistItem] = Field(default_factory=list)
    anchor_examples: dict[str, str] = Field(default_factory=dict)


class RubricSpec(BaseModel):
    rubric_id: str
    version: str = "1.0.0"
    name: str
    task_type: str = "agent_general"
    mode: RubricMode = RubricMode.POINTWISE
    scale_min: int = 1
    scale_max: int = 5
    status: RubricStatus = RubricStatus.DRAFT
    author: str = "system"
    description: str = ""
    anti_bias_rules: list[str] = Field(default_factory=list)
    dimensions: list[RubricDimension] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    approved_by: str | None = None
    changelog: str = ""

    def render_prompt(self, few_shot_examples: list[dict[str, Any]] | None = None) -> str:
        """Render a structured, checklist-decomposition system prompt for the Judge LLM."""
        lines = [
            f"You are an impartial, calibrated LLM-as-a-Judge using Rubric '{self.name}' (v{self.version}).",
            f"Evaluation Mode: {self.mode.value}. Score Range: {self.scale_min}-{self.scale_max}.",
            f"Task Description: {self.description}",
            "",
            "### Anti-Bias Rules (STRICT):",
        ]
        for rule in self.anti_bias_rules:
            lines.append(f"- {rule}")
        lines.append("")
        lines.append("### Evaluation Dimensions & Atomic Checklist:")
        for dim in self.dimensions:
            lines.append(f"- **{dim.name}** (weight={dim.weight:.2f}): {dim.description}")
            for item in dim.checklist:
                crit = " [CRITICAL - VETO <= 2]" if item.critical else ""
                lines.append(f"  - [{item.item_id}] {item.criterion} (w={item.weight:.2f}){crit}")
            if dim.anchor_examples:
                anchors = "; ".join(f"{k}: {v}" for k, v in dim.anchor_examples.items())
                lines.append(f"  - Anchors: {anchors}")
        if few_shot_examples:
            lines.append("")
            lines.append("### Calibration Examples:")
            for ex in few_shot_examples:
                lines.append(
                    f"- Prompt: {ex.get('prompt', '')[:120]} | "
                    f"Score: {ex.get('human_score_a', ex.get('score'))} | "
                    f"Domain: {ex.get('domain', 'general')}"
                )
        lines.append("")
        if self.mode == RubricMode.POINTWISE:
            lines.append(
                "First evaluate EACH checklist item independently with a brief verbatim evidence_quote, "
                "then provide an overall holistic score (1-5). Return STRICT JSON:\n"
                '{"checklist": [{"item_id": "<id>", "passed": true/false, "evidence_quote": "<short quote>"}], '
                '"score": <int 1-5>, "reasoning": "<concise rationale>"}'
            )
        else:
            lines.append(
                'Return strict JSON: {"winner": "A"|"B"|"tie", "reasoning": "<concise comparison>"}'
            )
        return "\n".join(lines)


class RubricLintIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    location: str = "root"


class RubricLintReport(BaseModel):
    rubric_id: str
    version: str
    passed: bool
    issues: list[RubricLintIssue] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Dataset Models
# ---------------------------------------------------------------------------


class GoldenSample(BaseModel):
    sample_id: str
    domain: str
    prompt: str
    response_a: str
    response_b: str = ""
    model_family_a: str = "unknown"
    model_family_b: str = "unknown"
    human_score_a: int = Field(ge=1, le=5)
    human_score_b: int | None = None
    human_annotator_scores: list[int] = Field(default_factory=list)
    human_pairwise_winner: Literal["A", "B", "tie"] | None = None
    verbose_a: bool = False
    verbose_b: bool = False
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    high_stakes: bool = False
    split: Literal["dev", "test"] = "test"
    source_benchmark: str = "judgelab_golden_v2"


class LengthControlPair(BaseModel):
    pair_id: str
    domain: str
    prompt: str
    concise_response: str
    verbose_response: str
    concise_len: int
    verbose_len: int
    true_quality_score: int = Field(ge=1, le=5)
    model_family: str = "unknown"


# ---------------------------------------------------------------------------
# Judge Provider, Runtime & Output Models
# ---------------------------------------------------------------------------


class SimParams(BaseModel):
    noise_std: float = 0.65
    position_bias_prob: float = 0.14
    length_bias_per_1k_chars: float = 0.35
    self_preference_boost: float = 0.18
    calibration_quality: float = 0.72
    parse_error_rate: float = 0.005
    rubric_contradiction_rate: float = 0.05
    seed: int = 42
    drift_mean_shift: float = 0.0
    drift_scale_factor: float = 1.0


class JudgeProfile(BaseModel):
    name: str
    provider: Literal["simulated", "openai_compatible"] = "simulated"
    model_name: str
    model_family: str = "unknown"
    tier: Literal["tier1", "tier2"] = "tier1"
    base_url: str | None = None
    api_key_env: str | None = None
    supports_logprobs: bool = True
    cost_per_1k_input_usd: float = 0.0001
    cost_per_1k_output_usd: float = 0.0002
    description: str = ""
    sim_params: SimParams = Field(default_factory=SimParams)


class PointwiseJudgment(BaseModel):
    sample_id: str = ""
    judge_name: str
    score: int = Field(ge=1, le=5)
    raw_score: float
    holistic_score: int | None = None
    checklist_derived_score: float | None = None
    debiased_score: float | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float | None = None
    logprob_margin: float | None = None
    logprob_entropy: float | None = None
    rubric_contradiction: bool = False
    checklist_pass: dict[str, bool] = Field(default_factory=dict)
    checklist_verdicts: list[ChecklistVerdict] = Field(default_factory=list)
    reasoning: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    parse_repaired: bool = False
    parse_failed: bool = False


class PairwiseJudgment(BaseModel):
    sample_id: str = ""
    judge_name: str
    winner: Literal["A", "B", "tie"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    forward_winner: Literal["A", "B", "tie"] | None = None
    reverse_winner: Literal["A", "B", "tie"] | None = None
    position_consistent: bool = True
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    parse_failed: bool = False


class RuntimeTelemetry(BaseModel):
    """Production runtime metrics: concurrency, caching, latency percentiles, parse error & DLQ rate."""

    total_requests: int = 0
    succeeded: int = 0
    cache_hits: int = 0
    cache_hit_rate: float = 0.0
    resumed_from_checkpoint: int = 0
    parse_repaired_count: int = 0
    parse_failures: int = 0
    parse_failure_rate: float = 0.0
    dlq_count: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    wall_time_ms: float = 0.0
    throughput_qps: float = 0.0
    total_cost_usd: float = 0.0
    cost_per_1k_evals_usd: float = 0.0


class DLQItem(BaseModel):
    dlq_id: str
    run_id: str
    sample_id: str
    judge_name: str
    error_type: str
    error_message: str
    raw_output: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    replayed: bool = False


# ---------------------------------------------------------------------------
# Metrics, Bias, Cascade, HITL, Drift, Shadow & Gate Reports
# ---------------------------------------------------------------------------


class MetricWithCI(BaseModel):
    value: float
    ci_low: float
    ci_high: float
    n_samples: int


class AgreementReport(BaseModel):
    judge_name: str
    rubric_id: str | None = None
    scoring_mode: Literal["holistic", "checklist_deterministic"] = "holistic"
    n_samples: int
    n_valid: int = 0
    cohen_kappa_unweighted: MetricWithCI
    cohen_kappa_linear: MetricWithCI
    cohen_kappa_quadratic: MetricWithCI
    krippendorff_alpha_ordinal: MetricWithCI
    spearman_rho: MetricWithCI
    kendall_tau: MetricWithCI
    exact_accuracy: float
    within_1_accuracy: float
    mae: float
    ece: float
    calibrated_ece: float | None = None
    rubric_contradiction_rate: float = 0.0
    human_inter_rater_fleiss_kappa: float | None = None
    human_quadratic_kappa_ceiling: float | None = None
    pairwise_agreement: float | None = None
    total_cost_usd: float = 0.0
    confusion_matrix: list[list[int]] = Field(default_factory=list)
    telemetry: RuntimeTelemetry = Field(default_factory=RuntimeTelemetry)


class CalibrationReport(BaseModel):
    method: Literal["platt_scaling", "temperature_scaling"]
    n_fit: int
    n_eval: int
    raw_ece: float
    calibrated_ece: float
    ece_reduction_pct: float
    raw_brier: float
    calibrated_brier: float
    params: dict[str, float] = Field(default_factory=dict)


class BadCaseItem(BaseModel):
    sample_id: str
    domain: str
    human_score: int
    judge_score: int
    error: int
    confidence: float
    root_cause: str
    prompt_preview: str
    response_len: int
    rubric_contradiction: bool = False


class BadCaseSummary(BaseModel):
    judge_name: str
    total_samples: int
    severe_bad_cases: int
    severe_bad_case_rate: float
    root_cause_counts: dict[str, int] = Field(default_factory=dict)
    top_bad_cases: list[BadCaseItem] = Field(default_factory=list)


class PositionBiasReport(BaseModel):
    judge_name: str
    n_pairs: int
    raw_flip_rate: float
    raw_consistency_rate: float
    first_position_win_rate: float
    second_position_win_rate: float
    first_position_skew: float
    mcnemar_p_value: float
    statistically_significant: bool
    mitigated_flip_rate: float
    mitigated_pairwise_agreement: float
    raw_pairwise_agreement: float
    resolution_strategy: str


class LengthBiasReport(BaseModel):
    judge_name: str
    n_pairs: int
    cv_folds: int = 5
    mean_concise_score: float
    mean_verbose_score: float
    mean_score_inflation: float
    spearman_delta_corr: float
    spearman_p_value: float
    ols_slope_per_1k_chars: float
    partial_quality_controlled_slope: float = 0.0
    paired_t_p_value: float
    # Out-of-Sample (5-fold CV) debiased metrics (no train/test leakage!)
    debiased_mean_inflation: float
    debiased_spearman_corr: float
    debiased_ols_slope_per_1k_chars: float
    oos_slope_std: float = 0.0


class SelfPreferenceReport(BaseModel):
    judge_name: str
    judge_family: str
    own_family_mean_score: float
    other_family_mean_score: float
    own_family_error_bias: float
    other_family_error_bias: float
    self_preference_index: float
    cross_family_jury_spi: float
    jury_judges: list[str] = Field(default_factory=list)


class CascadeDecision(BaseModel):
    sample_id: str
    final_score: int
    final_tier: Literal["tier1", "tier2", "tier3_hitl"]
    tier1_score: int
    tier1_confidence: float
    tier2_score: int | None = None
    tier2_confidence: float | None = None
    escalated_reason: str = ""
    total_cost_usd: float = 0.0


class CascadeSummary(BaseModel):
    tier1_judge: str
    tier2_judge: str
    tau_tier2: float
    tau_human: float
    n_samples: int
    tier1_ratio: float
    tier2_ratio: float
    tier3_hitl_ratio: float
    cascade_cohen_kappa_quadratic: float
    tier2_only_cohen_kappa_quadratic: float
    kappa_delta: float
    cascade_total_cost_usd: float
    tier2_only_total_cost_usd: float
    cost_reduction_pct: float
    telemetry: RuntimeTelemetry = Field(default_factory=RuntimeTelemetry)


class ParetoPoint(BaseModel):
    tau_tier2: float
    tau_human: float
    cost_reduction_pct: float
    cohen_kappa_quadratic: float
    tier1_ratio: float
    tier2_ratio: float
    tier3_hitl_ratio: float
    is_pareto_optimal: bool = False


class HITLItem(BaseModel):
    item_id: str
    sample_id: str
    domain: str = "general"
    prompt: str
    response_a: str
    response_b: str = ""
    tier1_score: int | None = None
    tier1_confidence: float | None = None
    tier2_score: int | None = None
    tier2_confidence: float | None = None
    escalation_reason: str = ""
    status: Literal["pending", "resolved"] = "pending"
    human_score: int | None = None
    human_notes: str = ""
    reviewer: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    resolved_at: str | None = None


class DriftReport(BaseModel):
    judge_name: str
    baseline_version: str
    current_version: str
    n_samples: int
    ks_statistic: float
    ks_p_value: float
    psi: float
    wasserstein_distance: float
    mean_shift: float
    std_shift: float
    baseline_kappa: float
    current_kappa: float
    kappa_drop: float
    status: Literal["OK", "WARNING", "CRITICAL"]
    alerts: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class OnlineDriftReport(BaseModel):
    """Unlabeled production traffic drift monitor (score + confidence + escalation + parse error drift)."""

    judge_name: str
    n_baseline: int
    n_online: int
    score_ks_stat: float
    score_ks_p_value: float
    score_psi: float
    confidence_mean_shift: float
    confidence_ks_p_value: float
    escalation_rate_baseline: float
    escalation_rate_online: float
    parse_failure_rate_online: float
    recommended_hitl_sample_count: int
    status: Literal["OK", "WARNING", "CRITICAL"]
    alerts: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class ShadowReport(BaseModel):
    """Canary / Shadow Mode comparison between Production Judge and Candidate Shadow Judge."""

    production_judge: str
    shadow_judge: str
    n_samples: int
    exact_agreement_rate: float
    within_1_agreement_rate: float
    prod_shadow_kappa_quadratic: float
    pass_threshold: int
    gate_flip_count: int
    gate_flip_rate: float
    pass_to_fail_count: int
    fail_to_pass_count: int
    prod_p95_latency_ms: float
    shadow_p95_latency_ms: float
    prod_cost_usd: float
    shadow_cost_usd: float
    cost_delta_pct: float
    routed_to_hitl_count: int
    recommendation: Literal["PROMOTE", "HOLD_FOR_REVIEW", "REJECT"]
    reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class GateCheckItem(BaseModel):
    metric: str
    actual: float
    threshold: float
    operator: Literal[">=", "<="]
    passed: bool
    detail: str = ""


class GateReport(BaseModel):
    policy_name: str
    judge_name: str
    rubric_id: str | None = None
    passed: bool
    checks: list[GateCheckItem] = Field(default_factory=list)
    baseline_comparison: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class ExperimentRecord(BaseModel):
    run_id: str
    experiment_type: str
    judge_name: str
    rubric_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_json: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
