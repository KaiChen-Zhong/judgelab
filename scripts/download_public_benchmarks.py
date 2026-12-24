"""Download real public human-annotated LLM-as-a-Judge benchmarks via Hugging Face Datasets Server API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from judgelab.benchmarks_io import (
    export_golden_jsonl,
    import_helpsteer2,
    import_mt_bench_human,
    import_rewardbench,
)


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    total: int,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        while len(rows) < total:
            batch = min(page_size, total - len(rows))
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            chunk = [item["row"] for item in data.get("rows", [])]
            if not chunk:
                break
            rows.extend(chunk)
            offset += len(chunk)
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "public" / "raw"
    out_dir = root / "data" / "public"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. NVIDIA HelpSteer2 (validation split -> 150 real human-rated samples, stratified)
    print("Downloading nvidia/HelpSteer2 (validation)...")
    hs_raw = _fetch_hf_rows("nvidia/HelpSteer2", "default", "validation", total=300)
    hs_raw_path = raw_dir / "helpsteer2_raw.jsonl"
    with hs_raw_path.open("w", encoding="utf-8") as f:
        for r in hs_raw:
            # Keep concise-to-moderate length prompts/responses for clean fast eval
            if len(str(r.get("prompt", ""))) <= 2500 and len(str(r.get("response", ""))) <= 3500:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hs_all = import_helpsteer2(hs_raw_path)
    # Stratify up to 150 samples (balanced across 1..5 score levels, 40 dev + 110 test)
    by_score: dict[int, list[Any]] = {s: [] for s in range(1, 6)}
    for s in hs_all:
        by_score[s.human_score_a].append(s)
    selected_hs = []
    # Round-robin pick to preserve natural diversity while ensuring every score level is represented
    while len(selected_hs) < 150 and any(by_score.values()):
        for sc in (1, 2, 3, 4, 5):
            if by_score[sc] and len(selected_hs) < 150:
                selected_hs.append(by_score[sc].pop(0))
    for i, s in enumerate(selected_hs):
        s.split = "dev" if i < 40 else "test"
    hs_out = export_golden_jsonl(selected_hs, out_dir / "helpsteer2_val_150.jsonl")
    print(f"Saved {len(selected_hs)} HelpSteer2 samples -> {hs_out}")

    # 2. LMSYS MT-Bench Human Judgments (human split -> 100 deduplicated turn-1 A/B/tie pairs)
    print("Downloading lmsys/mt_bench_human_judgments (human)...")
    mt_raw = _fetch_hf_rows("lmsys/mt_bench_human_judgments", "default", "human", total=400)
    mt_raw_path = raw_dir / "mt_bench_raw.jsonl"
    seen_pairs: set[tuple[Any, Any, Any]] = set()
    kept_mt = 0
    with mt_raw_path.open("w", encoding="utf-8") as f:
        for r in mt_raw:
            if r.get("turn", 1) != 1:
                continue
            key = (r.get("question_id"), r.get("model_a"), r.get("model_b"))
            if key in seen_pairs:
                continue
            conv_a = r.get("conversation_a") or []
            conv_b = r.get("conversation_b") or []
            if len(conv_a) < 2 or len(conv_b) < 2:
                continue
            if len(str(conv_a[1].get("content", ""))) > 3500 or len(str(conv_b[1].get("content", ""))) > 3500:
                continue
            seen_pairs.add(key)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept_mt += 1
            if kept_mt >= 100:
                break
    mt_samples = import_mt_bench_human(mt_raw_path, limit=100)
    mt_out = export_golden_jsonl(mt_samples, out_dir / "mt_bench_human_100.jsonl")
    print(f"Saved {len(mt_samples)} MT-Bench Human pairs -> {mt_out}")

    # 3. AllenAI RewardBench (filtered split -> 60 diverse chosen/rejected pairs)
    print("Downloading allenai/reward-bench (filtered)...")
    rb_raw = _fetch_hf_rows("allenai/reward-bench", "default", "filtered", total=100)
    rb_raw_path = raw_dir / "rewardbench_raw.jsonl"
    with rb_raw_path.open("w", encoding="utf-8") as f:
        for r in rb_raw:
            if len(str(r.get("chosen", ""))) <= 3000 and len(str(r.get("rejected", ""))) <= 3000:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rb_samples = import_rewardbench(rb_raw_path, limit=60)
    rb_out = export_golden_jsonl(rb_samples, out_dir / "rewardbench_60.jsonl")
    print(f"Saved {len(rb_samples)} RewardBench pairs -> {rb_out}")


if __name__ == "__main__":
    main()
