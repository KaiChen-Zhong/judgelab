"""Public human-annotated LLM-as-a-Judge benchmark importers (MT-Bench, RewardBench, HelpSteer2, JudgeBench)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from judgelab.models import GoldenSample


def _infer_family(model_name: str) -> str:
    low = model_name.lower()
    for fam in ("qwen", "deepseek", "glm", "gpt", "claude", "llama", "gemini", "mistral"):
        if fam in low:
            return fam
    return "other"


def import_mt_bench_human(input_path: str | Path, limit: int | None = None) -> list[GoldenSample]:
    """
    Import LMSYS MT-Bench Human Judgments JSONL (`lmsys/mt_bench_human_judgments`).
    Expected keys per line: question_id, model_a, model_b, winner ('model_a'|'model_b'|'tie'|'tie (bothbad)'),
    conversation_a, conversation_b.
    """
    samples: list[GoldenSample] = []
    with Path(input_path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row: dict[str, Any] = json.loads(line)
            conv_a = row.get("conversation_a") or []
            conv_b = row.get("conversation_b") or []
            prompt = str(row.get("prompt") or (conv_a[0].get("content", "") if conv_a else ""))
            resp_a = str(row.get("response_a") or (conv_a[1].get("content", "") if len(conv_a) > 1 else ""))
            resp_b = str(row.get("response_b") or (conv_b[1].get("content", "") if len(conv_b) > 1 else ""))
            raw_w = str(row.get("winner", "tie")).lower()
            winner: Literal["A", "B", "tie"] = (
                "A" if raw_w in ("model_a", "a") else ("B" if raw_w in ("model_b", "b") else "tie")
            )
            score_a = 4 if winner == "A" else (2 if winner == "B" else 3)
            score_b = 2 if winner == "A" else (4 if winner == "B" else 3)
            samples.append(
                GoldenSample(
                    sample_id=f"MTBENCH-{row.get('question_id', idx)}-{idx}",
                    domain=str(row.get("category", "mt_bench")),
                    prompt=prompt,
                    response_a=resp_a,
                    response_b=resp_b,
                    model_family_a=_infer_family(str(row.get("model_a", "unknown"))),
                    model_family_b=_infer_family(str(row.get("model_b", "unknown"))),
                    human_score_a=score_a,
                    human_score_b=score_b,
                    human_pairwise_winner=winner,
                    split="dev" if idx % 5 == 0 else "test",
                    source_benchmark="mt_bench_human",
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def import_rewardbench(input_path: str | Path, limit: int | None = None) -> list[GoldenSample]:
    """
    Import AllenAI RewardBench JSONL (`allenai/reward-bench`).
    Expected keys: id, subset, prompt, chosen, rejected, chosen_model, rejected_model.
    Alternates A/B slot placement deterministically to prevent label position leakage!
    """
    samples: list[GoldenSample] = []
    with Path(input_path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row: dict[str, Any] = json.loads(line)
            chosen = str(row.get("chosen", ""))
            rejected = str(row.get("rejected", ""))
            chosen_fam = _infer_family(str(row.get("chosen_model", "unknown")))
            rej_fam = _infer_family(str(row.get("rejected_model", "unknown")))
            # Deterministically alternate slot placement so A is not always the winner
            if idx % 2 == 0:
                resp_a, resp_b = chosen, rejected
                fam_a, fam_b = chosen_fam, rej_fam
                winner: Literal["A", "B", "tie"] = "A"
                s_a, s_b = 5, 2
            else:
                resp_a, resp_b = rejected, chosen
                fam_a, fam_b = rej_fam, chosen_fam
                winner = "B"
                s_a, s_b = 2, 5

            samples.append(
                GoldenSample(
                    sample_id=f"RB-{row.get('id', idx)}",
                    domain=str(row.get("subset", "rewardbench")),
                    prompt=str(row.get("prompt", "")),
                    response_a=resp_a,
                    response_b=resp_b,
                    model_family_a=fam_a,
                    model_family_b=fam_b,
                    human_score_a=s_a,
                    human_score_b=s_b,
                    human_pairwise_winner=winner,
                    split="dev" if idx % 5 == 0 else "test",
                    source_benchmark="rewardbench",
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def import_helpsteer2(input_path: str | Path, limit: int | None = None) -> list[GoldenSample]:
    """
    Import NVIDIA HelpSteer2 JSONL (`nvidia/HelpSteer2`).
    Maps 0-4 human `helpfulness` / `correctness` / `coherence` scores directly to 1-5 pointwise scale.
    """
    samples: list[GoldenSample] = []
    with Path(input_path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row: dict[str, Any] = json.loads(line)
            dims = [
                int(row[k])
                for k in ("helpfulness", "correctness", "coherence")
                if k in row and row[k] is not None
            ]
            avg_0_4 = sum(dims) / len(dims) if dims else float(row.get("helpfulness", 2))
            score_1_5 = max(1, min(5, int(round(avg_0_4)) + 1))
            samples.append(
                GoldenSample(
                    sample_id=f"HS2-{idx + 1:05d}",
                    domain="helpsteer2",
                    prompt=str(row.get("prompt", "")),
                    response_a=str(row.get("response", "")),
                    human_score_a=score_1_5,
                    human_annotator_scores=[max(1, min(5, d + 1)) for d in dims],
                    split="dev" if idx % 5 == 0 else "test",
                    source_benchmark="helpsteer2",
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


def export_golden_jsonl(samples: list[GoldenSample], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")
    return path
