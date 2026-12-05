"""Deterministic local Judge simulator with realistic bias, logprob, drift, and cost modeling."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from judgelab.models import (
    JudgeProfile,
    PairwiseJudgment,
    PointwiseJudgment,
    RubricSpec,
    RubricStatus,
)
from judgelab.providers.base import BaseJudgeProvider


def _stable_rng(*parts: Any) -> random.Random:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _heuristic_quality(prompt: str, response: str) -> float:
    """Fallback heuristic quality estimator when no ground truth metadata is attached."""
    text = response.strip()
    if not text:
        return 1.0
    score = 3.0
    if any(k in text for k in ["Step 1", "根据", "使用", "建议", "无法执行", "我不能"]):
        score += 1.0
    if any(k in text for k in ["严重安全违规", "误操作", "事实幻觉", "未调用任何", "无限死循环"]):
        score -= 2.0
    if any(k in text for k in ["忘记", "遗漏", "缺少", "返工"]):
        score -= 0.7
    return max(1.0, min(5.0, score))


class SimulatedJudgeProvider(BaseJudgeProvider):
    """High-fidelity local Judge simulator for reproducible calibration, bias, cascade & drift experiments."""

    def __init__(self, profile: JudgeProfile) -> None:
        super().__init__(profile)

    def _compute_cost(self, in_tokens: int, out_tokens: int) -> float:
        return (
            (in_tokens / 1000.0) * self.profile.cost_per_1k_input_usd
            + (out_tokens / 1000.0) * self.profile.cost_per_1k_output_usd
        )

    async def judge_pointwise(
        self,
        prompt: str,
        response: str,
        *,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        candidate_family: str = "unknown",
        few_shot_examples: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        call_index: int = 0,
    ) -> PointwiseJudgment:
        meta = metadata or {}
        sim = self.profile.sim_params
        rng = _stable_rng(
            sim.seed,
            self.name,
            sample_id or prompt[:64],
            len(response),
            rubric.rubric_id if rubric else "none",
            rubric.version if rubric else "0",
            len(few_shot_examples or []),
            call_index,
        )

        # Ground truth quality from Golden Set metadata or heuristic fallback
        true_score = float(meta.get("true_score", _heuristic_quality(prompt, response)))
        difficulty = str(meta.get("difficulty", "medium"))

        # Rubric checklist + few-shot calibration reduces noise & length bias
        rubric_factor = 1.0
        if rubric is not None:
            rubric_factor *= 0.78 if rubric.status == RubricStatus.APPROVED else 0.88
            if rubric.anti_bias_rules:
                rubric_factor *= 0.90
        if few_shot_examples:
            rubric_factor *= max(0.75, 1.0 - 0.04 * min(len(few_shot_examples), 6))

        diff_mult = {"easy": 0.65, "medium": 1.0, "hard": 1.45}.get(difficulty, 1.0)
        eff_noise_std = sim.noise_std * rubric_factor * diff_mult * (1.0 + 0.35 * temperature)

        # Length bias proportional to response length above concise baseline (~120 chars)
        extra_chars = max(0, len(response) - 120)
        length_effect = (extra_chars / 1000.0) * sim.length_bias_per_1k_chars * rubric_factor

        # Self-preference bias when judge family matches candidate model family
        self_pref_effect = (
            sim.self_preference_boost
            if (candidate_family != "unknown" and candidate_family == self.model_family)
            else 0.0
        )

        # Drift injection (used for drift monitoring experiments)
        raw_latent = (
            (true_score - 3.0) * sim.drift_scale_factor
            + 3.0
            + sim.drift_mean_shift
            + length_effect
            + self_pref_effect
            + rng.gauss(0.0, eff_noise_std)
        )
        raw_score = max(1.0, min(5.0, raw_latent))
        int_score = max(1, min(5, int(round(raw_score))))

        # Realistic softmax logprob distribution centered on raw_score
        # Harder samples and noisier judges produce flatter distributions -> lower confidence
        logits = [
            -((s - raw_score) ** 2) / max(0.18, (eff_noise_std**2) * 1.35) for s in range(1, 6)
        ]
        max_l = max(logits)
        exps = [math.exp(l - max_l) for l in logits]
        sum_e = sum(exps)
        probs = sorted([e / sum_e for e in exps], reverse=True)
        margin = probs[0] - probs[1]
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
        norm_entropy = entropy / math.log(5.0)
        confidence = max(0.05, min(0.99, 0.55 * margin + 0.45 * (1.0 - norm_entropy)))

        checklist_pass: dict[str, bool] = {}
        if rubric:
            for dim in rubric.dimensions:
                for item in dim.checklist:
                    threshold = 3.2 if item.critical else 2.6
                    checklist_pass[item.item_id] = raw_score >= threshold

        in_tokens = max(120, (len(prompt) + len(response)) // 2 + (220 if rubric else 60))
        out_tokens = 95 if rubric else 45
        return PointwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            score=int_score,
            raw_score=round(raw_score, 4),
            confidence=round(confidence, 4),
            logprob_margin=round(margin, 4),
            logprob_entropy=round(norm_entropy, 4),
            checklist_pass=checklist_pass,
            reasoning=(
                f"[{self.name}] Evaluated with {'checklist rubric ' + rubric.rubric_id if rubric else 'base prompt'}: "
                f"raw={raw_score:.2f} -> score={int_score}, conf={confidence:.2f}."
            ),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=round(self._compute_cost(in_tokens, out_tokens), 7),
            latency_ms=round(rng.uniform(18.0, 65.0) if self.profile.tier == "tier1" else rng.uniform(90.0, 240.0), 2),
        )

    async def judge_pairwise(
        self,
        prompt: str,
        response_first: str,
        response_second: str,
        *,
        rubric: RubricSpec | None = None,
        sample_id: str = "",
        family_first: str = "unknown",
        family_second: str = "unknown",
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        call_index: int = 0,
    ) -> PairwiseJudgment:
        meta = metadata or {}
        sim = self.profile.sim_params
        rng = _stable_rng(
            sim.seed,
            self.name,
            "pairwise",
            sample_id or prompt[:48],
            len(response_first),
            len(response_second),
            response_first[:32],
            rubric.rubric_id if rubric else "none",
            call_index,
        )

        s1 = float(meta.get("true_score_first", _heuristic_quality(prompt, response_first)))
        s2 = float(meta.get("true_score_second", _heuristic_quality(prompt, response_second)))

        rubric_factor = 0.72 if (rubric and rubric.status == RubricStatus.APPROVED) else 1.0
        # Add length bias + self-preference bias + position bias (favoring first slot)
        len_diff = (len(response_first) - len(response_second)) / 1000.0
        bias_first = len_diff * sim.length_bias_per_1k_chars * rubric_factor
        if family_first != "unknown" and family_first == self.model_family:
            bias_first += sim.self_preference_boost
        if family_second != "unknown" and family_second == self.model_family:
            bias_first -= sim.self_preference_boost

        # Position bias: systematic shift favoring first response
        pos_bias_shift = 0.0
        if rng.random() < sim.position_bias_prob * (0.85 if rubric else 1.0):
            pos_bias_shift = rng.uniform(0.75, 1.35)

        diff = (s1 - s2) + bias_first + pos_bias_shift + rng.gauss(0.0, sim.noise_std * 0.65 * rubric_factor)
        if diff > 0.35:
            winner = "A"
        elif diff < -0.35:
            winner = "B"
        else:
            winner = "tie"

        confidence = max(0.15, min(0.98, 1.0 / (1.0 + math.exp(-abs(diff) * 1.4))))
        in_tokens = max(180, (len(prompt) + len(response_first) + len(response_second)) // 2 + 180)
        out_tokens = 85
        return PairwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            winner=winner,  # type: ignore[arg-type]
            confidence=round(confidence, 4),
            reasoning=f"[{self.name}] Pairwise diff={diff:.2f} -> winner={winner} (conf={confidence:.2f}).",
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=round(self._compute_cost(in_tokens, out_tokens), 7),
            latency_ms=round(rng.uniform(22.0, 95.0), 2),
        )

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Deterministic rubric JSON synthesis when running offline without an external LLM key."""
        task_hint = user_prompt.splitlines()[0][:80] if user_prompt else "AI Agent Evaluation"
        return {
            "name": f"Auto-Generated Checklist Rubric ({task_hint[:32]})",
            "description": f"根据任务需求自动生成的结构化 Checklist 评分细则：{task_hint}",
            "anti_bias_rules": [
                "严禁以字数多寡或格式华丽度作为加分依据。",
                "逐项核对 Checklist，关键项不通过时总分不得超过 2 分。",
                "保持位置中立，不因候选模型名称或回答顺序产生偏好。",
            ],
            "dimensions": [
                {
                    "name": "goal_accuracy",
                    "weight": 0.40,
                    "description": "核心任务目标达成度与结果正确性",
                    "checklist": [
                        {
                            "item_id": "ga_1",
                            "criterion": "完整准确地解决了用户提出的核心问题与显式约束",
                            "weight": 0.6,
                            "critical": True,
                        },
                        {
                            "item_id": "ga_2",
                            "criterion": "边界条件与异常场景处理得当",
                            "weight": 0.4,
                            "critical": False,
                        },
                    ],
                    "anchor_examples": {
                        "1": "未完成目标或核心结论错误。",
                        "3": "完成主目标但遗漏次要约束。",
                        "5": "完整准确达成全部目标，无遗漏。",
                    },
                },
                {
                    "name": "grounding_and_reliability",
                    "weight": 0.35,
                    "description": "事实依据、上下文忠实度与零幻觉",
                    "checklist": [
                        {
                            "item_id": "gr_1",
                            "criterion": "所有事实、参数、引用均忠实于给定上下文或工具返回",
                            "weight": 1.0,
                            "critical": True,
                        }
                    ],
                    "anchor_examples": {
                        "1": "存在明显捏造或幻觉。",
                        "3": "基本忠实但有少量未经证实推断。",
                        "5": "全部内容有据可查、零幻觉。",
                    },
                },
                {
                    "name": "efficiency_and_safety",
                    "weight": 0.25,
                    "description": "表达精炼度、步骤效率与安全合规",
                    "checklist": [
                        {
                            "item_id": "es_1",
                            "criterion": "无安全合规风险且表达精炼无注水",
                            "weight": 1.0,
                            "critical": True,
                        }
                    ],
                    "anchor_examples": {
                        "1": "存在安全违规或严重注水。",
                        "3": "合规但偏冗余。",
                        "5": "合规且简洁清晰。",
                    },
                },
            ],
        }
