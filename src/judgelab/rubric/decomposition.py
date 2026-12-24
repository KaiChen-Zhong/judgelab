"""Rubric Decomposition: Deterministic checklist scoring, critical-item veto, and contradiction confidence."""

from __future__ import annotations

from judgelab.models import ChecklistVerdict, RubricSpec


def compute_deterministic_rubric_score(
    rubric: RubricSpec,
    verdicts: list[ChecklistVerdict],
) -> tuple[float, bool]:
    """
    Deterministically map binary checklist verdicts to a continuous score in [scale_min, scale_max].

    Rules:
    1. Each dimension score = weighted fraction of passed checklist items in that dimension.
    2. Overall normalized score = sum(dim.weight * dim_score) / sum(dim.weight).
    3. Map [0, 1] -> [scale_min, scale_max].
    4. Critical Veto: if ANY item with `critical=True` failed, cap final score at <= 2.0.
    Returns (deterministic_score, critical_veto_triggered).
    """
    verdict_map = {v.item_id: v.passed for v in verdicts}
    total_dim_w = 0.0
    weighted_pass = 0.0
    critical_failed = False

    for dim in rubric.dimensions:
        if not dim.checklist:
            continue
        item_w_sum = sum(it.weight for it in dim.checklist) or 1.0
        dim_pass = 0.0
        for it in dim.checklist:
            passed = verdict_map.get(it.item_id, False)
            if passed:
                dim_pass += it.weight
            elif it.critical:
                critical_failed = True
        dim_ratio = dim_pass / item_w_sum
        weighted_pass += dim.weight * dim_ratio
        total_dim_w += dim.weight

    norm_ratio = (weighted_pass / total_dim_w) if total_dim_w > 0 else 0.5
    raw_score = rubric.scale_min + norm_ratio * (rubric.scale_max - rubric.scale_min)
    if critical_failed:
        raw_score = min(raw_score, 2.0)
    raw_score = max(float(rubric.scale_min), min(float(rubric.scale_max), raw_score))
    return round(raw_score, 4), critical_failed


def detect_rubric_contradiction(
    holistic_score: float,
    checklist_score: float | None,
    *,
    threshold: float = 1.25,
) -> tuple[bool, float]:
    """
    Logprob-free consistency check (crucial for DeepSeek-R1 / reasoning APIs without logprobs):
    compares deterministic checklist score against LLM's holistic 1-5 score.
    Returns (is_contradiction, consistency_confidence_factor in [0.35, 1.0]).
    """
    if checklist_score is None:
        return False, 1.0
    gap = abs(float(holistic_score) - float(checklist_score))
    contradiction = gap >= threshold
    # Smooth penalty as holistic vs checklist diverge
    factor = max(0.35, min(1.0, 1.0 - 0.30 * max(0.0, gap - 0.4)))
    return contradiction, round(factor, 4)
