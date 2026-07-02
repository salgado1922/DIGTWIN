"""Config loading: base params + (optional) scenario overrides, deep-merged."""
from __future__ import annotations
import copy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def load_base(path: str | Path = None) -> dict:
    path = Path(path) if path else CONFIG_DIR / "base_params.yml"
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_scenarios(path: str | Path = None) -> dict:
    """Returns {scenario_name: full_param_dict} with base merged in."""
    path = Path(path) if path else CONFIG_DIR / "scenarios.yml"
    base = load_base()
    with open(path) as f:
        raw = yaml.safe_load(f)
    return {name: deep_merge(base, ov) for name, ov in raw["scenarios"].items()}
