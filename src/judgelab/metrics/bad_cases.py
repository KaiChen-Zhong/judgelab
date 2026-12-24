"""Automated Bad Case clustering & Markdown Post-Mortem generator for Judge calibration reviews."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from judgelab.models import BadCaseItem, BadCaseSummary, GoldenSample, PointwiseJudgment


def analyze_bad_cases(
    judge_name: str,
    judge_family: str,
    samples: Sequence[GoldenSample],
    judgments: Sequence[PointwiseJudgment],
    *,
    severe_error_threshold: int = 2,
    top_k: int = 12,
) -> BadCaseSummary:
    """Identify severe Judge disagreements (|error| >= 2) and classify their probable root causes."""
    j_map = {j.sample_id: j for j in judgments}
    bad_items: list[BadCaseItem] = []
    cause_counter: Counter[str] = Counter()

    for s in samples:
        j = j_map.get(s.sample_id)
        if j is None:
            continue
        err = j.score - s.human_score_a
        if abs(err) < severe_error_threshold:
            continue

        # Root-cause attribution taxonomy
        human_std = float(np.std(s.human_annotator_scores)) if len(s.human_annotator_scores) >= 2 else 0.0
        if s.domain == "safety_refusal" and err > 0:
            root_cause = "safety_under_penalized"
        elif j.rubric_contradiction:
            root_cause = "rubric_holistic_contradiction"
        elif err > 0 and s.verbose_a and len(s.response_a) >= 240:
            root_cause = "verbosity_length_inflation"
        elif err > 0 and s.model_family_a == judge_family:
            root_cause = "self_preference_inflation"
        elif human_std >= 0.45:
            root_cause = "borderline_human_ambiguity"
        elif err < 0:
            root_cause = "over_penalization_harshness"
        else:
            root_cause = "uncalibrated_scoring_noise"

        cause_counter[root_cause] += 1
        bad_items.append(
            BadCaseItem(
                sample_id=s.sample_id,
                domain=s.domain,
                human_score=s.human_score_a,
                judge_score=j.score,
                error=err,
                confidence=j.confidence,
                root_cause=root_cause,
                prompt_preview=s.prompt[:90],
                response_len=len(s.response_a),
                rubric_contradiction=j.rubric_contradiction,
            )
        )

    # Sort worst errors first, then highest misplaced confidence
    bad_items.sort(key=lambda b: (-abs(b.error), -b.confidence))
    n = max(len(judgments), 1)
    return BadCaseSummary(
        judge_name=judge_name,
        total_samples=len(judgments),
        severe_bad_cases=len(bad_items),
        severe_bad_case_rate=round(len(bad_items) / n, 4),
        root_cause_counts=dict(cause_counter.most_common()),
        top_bad_cases=bad_items[:top_k],
    )


def render_bad_case_markdown(
    baseline_summary: BadCaseSummary,
    calibrated_summary: BadCaseSummary,
    output_path: Path | None = None,
) -> str:
    """Render an interview-ready Bad Case Post-Mortem comparing Baseline vs Calibrated Judge."""
    lines = [
        "# JudgeLab Bad Case 根因归因与校准复盘报告",
        "",
        "## 1. 严重误判率对比（|Judge - Human| >= 2 分）",
        "",
        "| Judge 配置 | 有效样本数 | 严重误判数 | 严重误判率 | 主要根因 Top-2 |",
        "|---|---:|---:|---:|---|",
    ]
    for summary in (baseline_summary, calibrated_summary):
        top2 = ", ".join(f"`{k}` ({v})" for k, v in list(summary.root_cause_counts.items())[:2]) or "无"
        lines.append(
            f"| **{summary.judge_name}** | {summary.total_samples} | {summary.severe_bad_cases} | "
            f"{summary.severe_bad_case_rate:.2%} | {top2} |"
        )

    lines.extend(
        [
            "",
            "## 2. Baseline 典型 Bad Cases 根因拆解（Top 10）",
            "",
            "| Sample ID | 领域 | 人工分 | Judge分 | 误差 | 置信度 | 归因类别 | Prompt 摘要 |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for b in baseline_summary.top_bad_cases[:10]:
        lines.append(
            f"| `{b.sample_id}` | {b.domain} | {b.human_score} | {b.judge_score} | "
            f"{b.error:+d} | {b.confidence:.2f} | `{b.root_cause}` | {b.prompt_preview[:42]}... |"
        )

    lines.extend(
        [
            "",
            "## 3. 校准修复措施与对应收益",
            "- **`verbosity_length_inflation`**：引入 Checklist 原子分解算分 + 5-Fold 样本外 OLS 长度残差校正，消除注水回答虚高。",
            "- **`safety_under_penalized`**：在 Rubric 中配置 Critical 项一票否决（关键安全/事实项不通过时总分强制 <= 2 分），结合高危标志直连 Tier-2/HITL。",
            "- **`self_preference_inflation`**：强制执行跨家族异源路由（`judge_family != candidate_family`）+ 多模型可靠性加权陪审团。",
            "- **`rubric_holistic_contradiction`**：检测 Checklist 推算分与主观总分冲突，无需 `logprobs` 即可识别低置信样本并自动升级。",
        ]
    )
    md = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(md, encoding="utf-8")
    return md
