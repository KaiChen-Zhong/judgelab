"""Dataset loaders for Golden Set and Length-Control Counterfactual pairs."""

from __future__ import annotations

import json
from pathlib import Path

from judgelab.models import GoldenSample, LengthControlPair


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_golden_set(
    path: str | Path | None = None,
    *,
    split: str | None = None,
    limit: int | None = None,
) -> list[GoldenSample]:
    target = Path(path) if path else default_project_root() / "data" / "golden_set_400.jsonl"
    samples: list[GoldenSample] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = GoldenSample.model_validate(json.loads(line))
            if split and item.split != split:
                continue
            samples.append(item)
            if limit and len(samples) >= limit:
                break
    return samples


def load_length_control_pairs(
    path: str | Path | None = None,
    *,
    limit: int | None = None,
) -> list[LengthControlPair]:
    target = Path(path) if path else default_project_root() / "data" / "length_control_pairs.jsonl"
    pairs: list[LengthControlPair] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pairs.append(LengthControlPair.model_validate(json.loads(line)))
            if limit and len(pairs) >= limit:
                break
    return pairs
