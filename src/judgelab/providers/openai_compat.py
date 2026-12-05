"""OpenAI-compatible async provider for vLLM (Qwen3), DeepSeek, Qwen (DashScope), GLM, and OpenAI."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from typing import Any

import httpx

from judgelab.models import JudgeProfile, PairwiseJudgment, PointwiseJudgment, RubricSpec
from judgelab.providers.base import BaseJudgeProvider


def _extract_json(text: str) -> dict[str, Any]:
    """Robustly parse JSON from an LLM response (handles markdown code fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def _confidence_from_logprobs(
    logprobs_content: list[dict[str, Any]] | None,
) -> tuple[float, float | None, float | None]:
    """Extract (confidence, top1_top2_margin, normalized_entropy) from OpenAI-format logprobs."""
    if not logprobs_content:
        return 0.75, None, None

    # Find the token carrying the numeric score (1-5) or winner (A/B/tie)
    target_token = None
    for tok in logprobs_content:
        t = str(tok.get("token", "")).strip().strip('"')
        if t in {"1", "2", "3", "4", "5", "A", "B", "tie"}:
            target_token = tok
            break
    if target_token is None:
        target_token = logprobs_content[0]

    top_lps = target_token.get("top_logprobs") or []
    if not top_lps:
        lp = float(target_token.get("logprob", -0.3))
        prob = min(1.0, max(0.0, math.exp(lp)))
        return prob, None, None

    probs = [math.exp(float(item.get("logprob", -10.0))) for item in top_lps]
    total = sum(probs) or 1.0
    norm_probs = sorted([p / total for p in probs], reverse=True)
    margin = norm_probs[0] - (norm_probs[1] if len(norm_probs) > 1 else 0.0)
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in norm_probs)
    max_entropy = math.log(max(len(norm_probs), 2))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    confidence = max(0.0, min(1.0, 0.55 * margin + 0.45 * (1.0 - norm_entropy)))
    return round(confidence, 4), round(margin, 4), round(norm_entropy, 4)


class OpenAICompatibleProvider(BaseJudgeProvider):
    """Async HTTP client compatible with vLLM, DeepSeek, DashScope Qwen, Zhipu GLM, and OpenAI."""

    def __init__(self, profile: JudgeProfile, timeout_s: float = 60.0, max_retries: int = 3) -> None:
        super().__init__(profile)
        self.base_url = (profile.base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv(profile.api_key_env or "OPENAI_API_KEY", "EMPTY")
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    async def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        request_logprobs: bool = True,
    ) -> tuple[dict[str, Any], float]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.profile.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions", headers=headers, json=payload
                    )
                    # Some commercial endpoints reject logprobs or response_format; retry gracefully
                    if resp.status_code == 400 and request_logprobs:
                        payload.pop("logprobs", None)
                        payload.pop("top_logprobs", None)
                        request_logprobs = False
                        continue
                    resp.raise_for_status()
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    return resp.json(), latency_ms
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"LLM API call failed for {self.name}: {last_err}")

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
        sys_prompt = (
            rubric.render_prompt(few_shot_examples)
            if rubric
            else 'Rate the response 1-5 in strict JSON: {"score": <int 1-5>, "reasoning": "<text>"}'
        )
        user_prompt = f"### User Prompt\n{prompt}\n\n### Candidate Response\n{response}"
        data, latency_ms = await self._chat_completion(sys_prompt, user_prompt, temperature=temperature)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        parsed = _extract_json(content)
        raw_score = float(parsed.get("score", 3))
        score = max(1, min(5, int(round(raw_score))))
        lp_content = (choice.get("logprobs") or {}).get("content")
        conf, margin, entropy = _confidence_from_logprobs(lp_content)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", len(sys_prompt + user_prompt) // 4))
        out_tok = int(usage.get("completion_tokens", len(content) // 4))
        return PointwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            score=score,
            raw_score=raw_score,
            confidence=conf,
            logprob_margin=margin,
            logprob_entropy=entropy,
            checklist_pass={k: bool(v) for k, v in (parsed.get("checklist_pass") or {}).items()},
            reasoning=str(parsed.get("reasoning", "")),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._compute_cost(in_tok, out_tok),
            latency_ms=round(latency_ms, 2),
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
        sys_prompt = (
            rubric.render_prompt()
            if rubric
            else 'Compare Response A and Response B. Return strict JSON: {"winner": "A"|"B"|"tie", "reasoning": "<text>"}'
        )
        user_prompt = (
            f"### User Prompt\n{prompt}\n\n"
            f"### Response A\n{response_first}\n\n"
            f"### Response B\n{response_second}"
        )
        data, latency_ms = await self._chat_completion(sys_prompt, user_prompt, temperature=temperature)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        parsed = _extract_json(content)
        winner_raw = str(parsed.get("winner", "tie")).strip()
        winner = winner_raw if winner_raw in {"A", "B", "tie"} else "tie"
        lp_content = (choice.get("logprobs") or {}).get("content")
        conf, _, _ = _confidence_from_logprobs(lp_content)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", len(sys_prompt + user_prompt) // 4))
        out_tok = int(usage.get("completion_tokens", len(content) // 4))
        return PairwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            winner=winner,  # type: ignore[arg-type]
            confidence=conf,
            reasoning=str(parsed.get("reasoning", "")),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._compute_cost(in_tok, out_tok),
            latency_ms=round(latency_ms, 2),
        )

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        data, _ = await self._chat_completion(
            system_prompt, user_prompt, temperature=0.2, request_logprobs=False
        )
        return _extract_json(data["choices"][0]["message"]["content"])
