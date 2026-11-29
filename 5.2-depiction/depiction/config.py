"""Load the Depiction config files (taxonomy, design, templates, seed subjects)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from . import CONFIG


@dataclass
class DepictionConfig:
    taxonomy: dict
    design: dict

    def phase(self, name: str) -> dict:
        try:
            return self.design["phases"][name]
        except KeyError:
            raise SystemExit(f"unknown phase {name!r}; choose from {list(self.design['phases'])}")


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load(config_dir: Path | str = CONFIG) -> DepictionConfig:
    d = Path(config_dir)
    cfg = DepictionConfig(
        taxonomy=_read(d / "taxonomy.yaml"),
        design=_read(d / "design.yaml"),
    )
    return cfg


def label_values(tax: dict) -> dict[str, list]:
    """Allowed values for every labeled attribute (depicted + portrayal)."""
    out: dict[str, list] = {}
    for fname in ("depicted_attributes", "portrayal_attributes"):
        for attr, vals in tax["facets"][fname]["attributes"].items():
            if isinstance(vals, list):
                out[attr] = [str(v) for v in vals]
    return out
