"""Configuration loader for LVT Île-de-France pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path
    raw: dict[str, Any]

    @property
    def departments(self) -> list[str]:
        return [str(d) for d in self.raw["departments"]]

    @property
    def rings(self) -> dict[str, list[str]]:
        return {k: [str(d) for d in v] for k, v in self.raw["rings"].items()}

    @property
    def dvf_sources(self) -> dict[str, str]:
        return {str(k): str(v) for k, v in self.raw["dvf_sources"].items()}

    @property
    def cadastre_url_template(self) -> str:
        return str(self.raw["cadastre"]["etalab_parcelles_url"])

    @property
    def crs_metric(self) -> str:
        return str(self.raw["project"]["crs_metric"])

    @property
    def crs_wgs84(self) -> str:
        return str(self.raw["project"]["crs_wgs84"])

    @property
    def cbd_lon_lat(self) -> tuple[float, float]:
        cbd = self.raw["project"]["cbd_reference"]
        return float(cbd["lon"]), float(cbd["lat"])

    @property
    def cleaning(self) -> dict[str, Any]:
        return dict(self.raw["cleaning"])

    def path(self, key: str) -> Path:
        p = self.root_dir / self.raw["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(config_path: str | Path = "configs/idf.yaml") -> ProjectConfig:
    path = Path(config_path).resolve()
    root_dir = path.parent.parent
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ProjectConfig(root_dir=root_dir, raw=raw)
