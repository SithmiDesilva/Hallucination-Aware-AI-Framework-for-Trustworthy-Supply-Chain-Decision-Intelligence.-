"""Config and path helpers shared by all packages.

Purpose in the research: Central place for the repo paths (data/raw, data/processed, cards, runs) and
  for loading configs/base.yaml. Every module reads its settings through it, so a run is fully described
  by one config file (reproducibility).
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CARDS = ROOT / "data" / "cards"
RUNS = ROOT / "runs"


def load_config(path: str | Path = ROOT / "configs" / "base.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
