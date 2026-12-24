"""OpenAI-compatible async provider with strict JSON validation, repair retry, checklist decomposition & DLQ raising."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from typing import Any

import httpx

from judgelab.models import (
    ChecklistVerdict,
    JudgeProfile,
    PairwiseJudgment,
    PointwiseJudgment,
    RubricSpec,
)
from judgelab.providers.base import BaseJudgeProvider
from judgelab.rubric.decomposition import (
    compute_deterministic_rubric_score,
    detect_rubric_contradiction,
)
from judgelab.runtime.executor import JudgeParseError


def extract_json_strict(text: str) -> tuple[dict[str, Any], bool]:
    """
    Strictly parse JSON from LLM output.
    Returns (parsed_dict, was_repaired). Raises JudgeParseError if invalid.
    """
    cleaned = text.strip()
    # Strip <think>...</think> blocks emitted by reasoning models (DeepSeek-R1 / Qwen3 thinking)
    repaired = False
    if "<think>" in cleaned:
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
        repaired = True

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, repaired
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
    if brace_match:
        try:
            obj = json.loads(brace_match.group(1))
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    raise JudgeParseError("Failed to parse valid JSON object from LLM judge output.", raw_output=text)


def _confidence_from_logprobs(
    logprobs_content: list[dict[str, Any]] | None,
) -> tuple[float | None, float | None, float | None]:
    """Extract (confidence, top1_top2_margin, normalized_entropy) from OpenAI-format logprobs."""
    if not logprobs_content:
        return None, None, None

    target_token = None
    for tok in logprobs_content:
        t = str(tok.get("token", "")).strip().strip('"')
        if t in {"1", "2", "3", "4", "5", "A", "B", "tie"}:
            target_token = tok
            break
    if target_token is None:
        return None, None, None

    top_lps = target_token.get("top_logprobs") or []
    if not top_lps:
        lp = float(target_token.get("logprob", -0.3))
        prob = min(1.0, max(0.0, math.exp(lp)))
        return round(prob, 4), None, None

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
    """
    Production async HTTP client compatible with vLLM, DeepSeek, DashScope Qwen, Zhipu GLM, Ollama, and OpenAI.
    Includes structured-output repair retry, strict schema bounds enforcement (raises JudgeParseError -> DLQ),
    and deterministic checklist scoring with contradiction-based confidence for logprob-free models.
    """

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
        use_lp = request_logprobs and self.profile.supports_logprobs
        payload: dict[str, Any] = {
            "model": self.profile.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if use_lp:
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
                    if resp.status_code == 400 and ("logprobs" in payload or "response_format" in payload):
                        payload.pop("logprobs", None)
                        payload.pop("top_logprobs", None)
                        payload.pop("response_format", None)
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
        content = str(choice["message"]["content"] or "")
        repaired = False

        try:
            parsed, repaired = extract_json_strict(content)
        except JudgeParseError:
            # Single structured repair retry before routing to DLQ
            repair_data, lat2 = await self._chat_completion(
                "Extract and repair the following evaluation into valid strict JSON with key `score` (integer 1-5), optional `checklist`, and `reasoning`.",
                content,
                temperature=0.0,
                request_logprobs=False,
            )
            latency_ms += lat2
            content = str(repair_data["choices"][0]["message"]["content"] or "")
            parsed, _ = extract_json_strict(content)
            repaired = True

        if "score" not in parsed:
            raise JudgeParseError("Missing required 'score' field in Judge JSON.", raw_output=content)
        try:
            holistic_raw = float(parsed["score"])
        except (TypeError, ValueError) as exc:
            raise JudgeParseError(f"Non-numeric score: {parsed['score']!r}", raw_output=content) from exc

        if not (1.0 <= holistic_raw <= 5.0):
            raise JudgeParseError(f"Score {holistic_raw} outside valid [1, 5] range.", raw_output=content)
        holistic_int = int(round(holistic_raw))

        # Parse atomic checklist verdicts & run deterministic scoring when rubric is active
        verdicts: list[ChecklistVerdict] = []
        checklist_pass: dict[str, bool] = {}
        checklist_derived: float | None = None
        if isinstance(parsed.get("checklist"), list):
            for row in parsed["checklist"]:
                if isinstance(row, dict) and "item_id" in row:
                    v = ChecklistVerdict(
                        item_id=str(row["item_id"]),
                        passed=bool(row.get("passed", False)),
                        evidence_quote=str(row.get("evidence_quote", ""))[:200],
                    )
                    verdicts.append(v)
                    checklist_pass[v.item_id] = v.passed
        elif isinstance(parsed.get("checklist_pass"), dict):
            for k, v in parsed["checklist_pass"].items():
                verdicts.append(ChecklistVerdict(item_id=str(k), passed=bool(v)))
                checklist_pass[str(k)] = bool(v)

        if rubric is not None and verdicts:
            checklist_derived, critical_veto = compute_deterministic_rubric_score(rubric, verdicts)
        else:
            critical_veto = False

        contradiction, cons_factor = detect_rubric_contradiction(holistic_raw, checklist_derived)

        # Blend deterministic checklist score with holistic score for fine-grained 1-5 resolution,
        # while strictly enforcing Critical Item Veto (<= 2.0) whenever a critical item fails!
        if checklist_derived is not None:
            effective_raw = 0.5 * checklist_derived + 0.5 * holistic_raw
            if critical_veto:
                effective_raw = min(effective_raw, 2.0)
        else:
            effective_raw = holistic_raw
        final_score = max(1, min(5, int(round(effective_raw))))

        lp_content = (choice.get("logprobs") or {}).get("content")
        lp_conf, margin, entropy = _confidence_from_logprobs(lp_content)
        base_conf = lp_conf if lp_conf is not None else 0.78
        final_conf = round(max(0.05, min(0.99, base_conf * cons_factor)), 4)

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", len(sys_prompt + user_prompt) // 4))
        out_tok = int(usage.get("completion_tokens", len(content) // 4))
        return PointwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            score=final_score,
            raw_score=round(effective_raw, 4),
            holistic_score=holistic_int,
            checklist_derived_score=checklist_derived,
            confidence=final_conf,
            logprob_margin=margin,
            logprob_entropy=entropy,
            rubric_contradiction=contradiction,
            checklist_pass=checklist_pass,
            checklist_verdicts=verdicts,
            reasoning=str(parsed.get("reasoning", "")),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._compute_cost(in_tok, out_tok),
            latency_ms=round(latency_ms, 2),
            parse_repaired=repaired,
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
        content = str(choice["message"]["content"] or "")
        parsed, _ = extract_json_strict(content)
        winner_raw = str(parsed.get("winner", "")).strip()
        if winner_raw not in {"A", "B", "tie"}:
            raise JudgeParseError(f"Invalid pairwise winner: {winner_raw!r}", raw_output=content)
        lp_content = (choice.get("logprobs") or {}).get("content")
        lp_conf, _, _ = _confidence_from_logprobs(lp_content)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", len(sys_prompt + user_prompt) // 4))
        out_tok = int(usage.get("completion_tokens", len(content) // 4))
        return PairwiseJudgment(
            sample_id=sample_id,
            judge_name=self.name,
            winner=winner_raw,  # type: ignore[arg-type]
            confidence=lp_conf if lp_conf is not None else 0.78,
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
        parsed, _ = extract_json_strict(str(data["choices"][0]["message"]["content"] or ""))
        return parsed
