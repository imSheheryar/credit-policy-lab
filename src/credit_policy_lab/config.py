"""Typed access to the YAML experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def sim(self) -> dict[str, Any]:
        return self.raw["simulation"]

    @property
    def constraints(self) -> dict[str, float]:
        return self.raw["constraints"]

    @property
    def modeling(self) -> dict[str, Any]:
        return self.raw["modeling"]

    @property
    def policy_cfg(self) -> dict[str, Any]:
        return self.raw["policy"]

    @property
    def guardrails(self) -> dict[str, float]:
        return self.raw["guardrails"]

    @property
    def experiments(self) -> dict[str, Any]:
        return self.raw["experiments"]

    @property
    def artifacts_dir(self) -> Path:
        p = ROOT / self.raw["paths"]["artifacts"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def figures_dir(self) -> Path:
        p = ROOT / self.raw["paths"]["figures"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def warehouse_path(self) -> Path:
        return ROOT / self.raw["paths"]["warehouse"]

    @property
    def calibration_path(self) -> Path:
        return ROOT / self.raw["paths"]["calibration"]


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return Config(raw=yaml.safe_load(f))
