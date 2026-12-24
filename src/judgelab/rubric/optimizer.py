"""DSPy-style iterative Few-Shot & Instruction Prompt Optimizer for LLM-as-a-Judge."""

from __future__ import annotations

import random
from typing import Any, Sequence

from judgelab.models import GoldenSample, RubricSpec
from judgelab.providers.base import BaseJudgeProvider


class PromptOptimizer:
    """
    BootstrapFewShot-style optimizer: searches stratified few-shot calibration sets
    on the Dev split to maximize quadratic Cohen's κ against human experts.
    """

    def __init__(self, provider: BaseJudgeProvider, seed: int = 42) -> None:
        self.provider = provider
        self.seed = seed

    async def optimize(
        self,
        rubric: RubricSpec,
        dev_samples: Sequence[GoldenSample],
        *,
        candidate_k_values: Sequence[int] = (0, 2, 4, 6),
        trials_per_k: int = 2,
    ) -> dict[str, Any]:
        rng = random.Random(self.seed)
        eval_pool = list(dev_samples)
        if len(eval_pool) < 10:
            raise ValueError("PromptOptimizer requires at least 10 dev samples.")

        # Hold out a small pool for selecting few-shot exemplars across score levels 1..5
        by_score: dict[int, list[GoldenSample]] = {s: [] for s in range(1, 6)}
        for s in eval_pool:
            by_score[s.human_score_a].append(s)

        best_kappa = -1.0
        best_examples: list[dict[str, Any]] = []
        best_k = 0
        history: list[dict[str, Any]] = []

        for k in candidate_k_values:
            n_trials = 1 if k == 0 else trials_per_k
            for trial in range(n_trials):
                exemplars: list[dict[str, Any]] = []
                if k > 0:
                    chosen: list[GoldenSample] = []
                    # Stratified pick across score levels first
                    for score_level in [1, 3, 5, 2, 4]:
                        if len(chosen) >= k:
                            break
                        bucket = by_score[score_level]
                        if bucket:
                            chosen.append(rng.choice(bucket))
                    while len(chosen) < k:
                        chosen.append(rng.choice(eval_pool))
                    exemplars = [c.model_dump() for c in chosen[:k]]

                chosen_ids = {e["sample_id"] for e in exemplars}
                val_subset = [s for s in eval_pool if s.sample_id not in chosen_ids][:40]

                y_true: list[int] = []
                y_pred: list[int] = []
                for sample in val_subset:
                    j = await self.provider.judge_pointwise(
                        sample.prompt,
                        sample.response_a,
                        rubric=rubric,
                        sample_id=sample.sample_id,
                        candidate_family=sample.model_family_a,
                        few_shot_examples=exemplars,
                        metadata={
                            "true_score": sample.human_score_a,
                            "difficulty": sample.difficulty,
                        },
                    )
                    y_true.append(sample.human_score_a)
                    y_pred.append(j.score)

                from judgelab.metrics.agreement import cohen_kappa

                kappa = cohen_kappa(y_true, y_pred, weights="quadratic")
                history.append({"k": k, "trial": trial, "dev_kappa_quadratic": round(kappa, 4)})
                if kappa > best_kappa:
                    best_kappa = kappa
                    best_examples = exemplars
                    best_k = k

        return {
            "judge_name": self.provider.name,
            "rubric_id": rubric.rubric_id,
            "best_k": best_k,
            "best_dev_kappa_quadratic": round(best_kappa, 4),
            "selected_exemplar_ids": [e["sample_id"] for e in best_examples],
            "selected_exemplars": best_examples,
            "trials": history,
        }
