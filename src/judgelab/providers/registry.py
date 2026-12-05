"""Registry loading Judge profiles from YAML and creating provider instances."""

from __future__ import annotations

from pathlib import Path

import yaml

from judgelab.models import JudgeProfile, SimParams
from judgelab.providers.base import BaseJudgeProvider
from judgelab.providers.openai_compat import OpenAICompatibleProvider
from judgelab.providers.simulator import SimulatedJudgeProvider


class JudgeProviderRegistry:
    def __init__(self, profiles: dict[str, JudgeProfile] | None = None) -> None:
        self._profiles: dict[str, JudgeProfile] = profiles or {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "JudgeProviderRegistry":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        profiles: dict[str, JudgeProfile] = {}
        for name, cfg in (raw.get("judges") or {}).items():
            cfg = dict(cfg)
            cfg["name"] = name
            profiles[name] = JudgeProfile.model_validate(cfg)
        return cls(profiles)

    def list_profiles(self) -> list[JudgeProfile]:
        return list(self._profiles.values())

    def get_profile(self, name: str) -> JudgeProfile:
        if name not in self._profiles:
            raise KeyError(f"Unknown judge profile '{name}'. Available: {list(self._profiles.keys())}")
        return self._profiles[name]

    def register(self, profile: JudgeProfile) -> None:
        self._profiles[profile.name] = profile

    def get_provider(
        self,
        name: str,
        *,
        sim_overrides: dict[str, float | int] | None = None,
    ) -> BaseJudgeProvider:
        profile = self.get_profile(name).model_copy(deep=True)
        if sim_overrides:
            sim_dict = profile.sim_params.model_dump()
            sim_dict.update(sim_overrides)
            profile.sim_params = SimParams.model_validate(sim_dict)
        if profile.provider == "openai_compatible":
            return OpenAICompatibleProvider(profile)
        return SimulatedJudgeProvider(profile)
