"""UK CPI forecasting pipeline (reproducible analytical pipeline)."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config/config.yaml") -> dict:
    """Load the YAML config, resolving relative paths against the project root."""
    cfg_path = (PROJECT_ROOT / path) if not Path(path).is_absolute() else Path(path)
    with open(cfg_path) as f:
        return yaml.safe_load(f)


__all__ = ["load_config", "PROJECT_ROOT"]
