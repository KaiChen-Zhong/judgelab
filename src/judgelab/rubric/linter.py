"""Static Rubric Linter to catch ambiguous criteria, invalid weights, and missing anchors."""

from __future__ import annotations

from judgelab.models import RubricLintIssue, RubricLintReport, RubricSpec

AMBIGUOUS_PHRASES = [
    "尽量好",
    "合理即可",
    "感觉不错",
    "视情况而定",
    "大概",
    "good enough",
    "as appropriate",
    "reasonable",
    "nice",
]


def lint_rubric(rubric: RubricSpec) -> RubricLintReport:
    """Validate structural quality, weight normalization, anchors, and anti-bias coverage."""
    issues: list[RubricLintIssue] = []

    if not rubric.dimensions:
        issues.append(
            RubricLintIssue(
                severity="error",
                code="NO_DIMENSIONS",
                message="Rubric must define at least one evaluation dimension.",
            )
        )
    else:
        weight_sum = sum(d.weight for d in rubric.dimensions)
        if abs(weight_sum - 1.0) > 1e-2:
            issues.append(
                RubricLintIssue(
                    severity="error",
                    code="WEIGHT_SUM_INVALID",
                    message=f"Dimension weights sum to {weight_sum:.3f}, expected 1.000 (±0.01).",
                )
            )

        seen_names: set[str] = set()
        for dim in rubric.dimensions:
            if dim.name in seen_names:
                issues.append(
                    RubricLintIssue(
                        severity="error",
                        code="DUPLICATE_DIMENSION",
                        message=f"Duplicate dimension name '{dim.name}'.",
                        location=f"dimensions.{dim.name}",
                    )
                )
            seen_names.add(dim.name)

            if not dim.checklist:
                issues.append(
                    RubricLintIssue(
                        severity="error",
                        code="EMPTY_CHECKLIST",
                        message=f"Dimension '{dim.name}' has no binary/verifiable checklist items.",
                        location=f"dimensions.{dim.name}",
                    )
                )

            if len(dim.anchor_examples) < 2:
                issues.append(
                    RubricLintIssue(
                        severity="warning",
                        code="FEW_ANCHORS",
                        message=f"Dimension '{dim.name}' should include at least 2 anchor examples (low/high).",
                        location=f"dimensions.{dim.name}",
                    )
                )

            for item in dim.checklist:
                lower_crit = item.criterion.lower()
                for phrase in AMBIGUOUS_PHRASES:
                    if phrase in lower_crit:
                        issues.append(
                            RubricLintIssue(
                                severity="warning",
                                code="AMBIGUOUS_CRITERION",
                                message=(
                                    f"Checklist item '{item.item_id}' contains ambiguous wording '{phrase}'. "
                                    "Replace with observable binary criteria."
                                ),
                                location=f"dimensions.{dim.name}.{item.item_id}",
                            )
                        )

    if not rubric.anti_bias_rules:
        issues.append(
            RubricLintIssue(
                severity="warning",
                code="MISSING_ANTI_BIAS_RULES",
                message="Rubric lacks explicit anti-bias rules (position/verbosity/style neutrality).",
            )
        )

    passed = not any(i.severity == "error" for i in issues)
    return RubricLintReport(
        rubric_id=rubric.rubric_id,
        version=rubric.version,
        passed=passed,
        issues=issues,
    )
