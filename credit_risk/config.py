"""
Configuration loading.
"""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str = "config/synthetic.yaml") -> dict:
    """Loads the configuration. Relative paths (the config file and the ones
    inside it) are resolved from the project root, so everything works from
    any working directory."""
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    for key in ("raw_path", "processed_path"):
        config["data"][key] = str(PROJECT_ROOT / config["data"][key])
    for key, value in config["paths"].items():
        config["paths"][key] = str(PROJECT_ROOT / value)
    return config
