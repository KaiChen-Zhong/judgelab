"""Tests for Rubric generation/linting/registry/optimizer and Bias diagnostics & mitigation."""

from __future__ import annotations

from pathlib import Path

import pytest

from judgelab.bias.length import LengthBiasAuditor
from judgelab.bias.position import PositionBiasAuditor
from judgelab.bias.self_preference import SelfPreferenceAuditor
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.models import ChecklistItem, RubricDimension, RubricSpec, RubricStatus
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.generator import RubricGenerator
from judgelab.rubric.linter import lint_rubric
from judgelab.rubric.optimizer import PromptOptimizer
from judgelab.rubric.registry import RubricRegistry
from judgelab.storage import JudgeLabStorage


@pytest.mark.asyncio
async def test_rubric_generate_lint_approve_and_diff(tmp_path: Path) -> None:
    root = default_project_root()
    storage = JudgeLabStorage(tmp_path / "test.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    registry = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    await registry.sync_from_dir()

    gen = RubricGenerator(providers.get_provider("strong-deepseek-r1"))
    spec, lint = await gen.generate("评估 SQL 生成 Agent 的语法正确性与查询效率", rubric_id="sql_agent")
    assert lint.passed is True
    assert spec.status == RubricStatus.DRAFT
    await registry.register(spec)

    approved = await registry.approve("sql_agent", "1.0.0", approver="qa-lead")
    assert approved.status == RubricStatus.APPROVED

    # Bad rubric fails linter
    bad = RubricSpec(
        rubric_id="bad_rubric",
        name="Bad",
        dimensions=[
            RubricDimension(
                name="only_dim",
                weight=0.5,  # sum != 1.0
                description="bad",
                checklist=[ChecklistItem(item_id="c1", criterion="合理即可")],
            )
        ],
    )
    bad_lint = lint_rubric(bad)
    assert bad_lint.passed is False
    codes = {i.code for i in bad_lint.issues}
    assert "WEIGHT_SUM_INVALID" in codes
    assert "AMBIGUOUS_CRITERION" in codes


@pytest.mark.asyncio
async def test_prompt_optimizer_and_bias_auditors() -> None:
    root = default_project_root()
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=80)
    lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl", limit=30)

    t1 = providers.get_provider("calibrated-qwen3-8b")
    t2 = providers.get_provider("strong-deepseek-r1")
    base = providers.get_provider("baseline-uncalibrated")

    # Position bias mitigation should reduce flip rate
    pos_rep, _ = await PositionBiasAuditor(base, escalation_provider=t2).audit(
        samples, strategy="escalate"
    )
    assert pos_rep.raw_flip_rate > pos_rep.mitigated_flip_rate

    # Length bias debiasing should reduce score inflation slope
    len_rep = await LengthBiasAuditor(base).audit(lc_pairs)
    assert len_rep.ols_slope_per_1k_chars > 0.1
    assert abs(len_rep.debiased_ols_slope_per_1k_chars) < abs(len_rep.ols_slope_per_1k_chars)

    # Self-preference cross-family jury should reduce SPI
    jury = [
        providers.get_provider("strong-deepseek-r1"),
        providers.get_provider("strong-glm4-plus"),
        providers.get_provider("strong-qwen3-72b"),
    ]
    sp_rep = await SelfPreferenceAuditor(base, jury_judges=jury).audit(samples)
    assert abs(sp_rep.cross_family_jury_spi) < abs(sp_rep.self_preference_index)

    # Prompt optimizer runs cleanly on dev samples
    storage_tmp = JudgeLabStorage(root / ".judgelab_data" / "test_opt.db")
    reg = RubricRegistry(storage_tmp, seed_dir=root / "configs" / "rubrics")
    await reg.sync_from_dir()
    rubric = await reg.get("agent_general_pointwise")
    assert rubric is not None
    opt = await PromptOptimizer(t1).optimize(rubric, samples[:50], candidate_k_values=(0, 4), trials_per_k=1)
    assert opt["best_dev_kappa_quadratic"] > 0.5
