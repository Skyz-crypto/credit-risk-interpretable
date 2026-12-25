"""
Raw data loading.

Real datasets are read from data/raw/. The synthetic one is generated there the
first time, so the whole pipeline can be run during development and demos.
"""
from pathlib import Path

import pandas as pd

from credit_risk.config import load_config
from credit_risk.data.give_me_some_credit import load_give_me_some_credit
from credit_risk.data.synthetic import generate_synthetic_data


def load_raw_data(config: dict) -> pd.DataFrame:
    """Loads the raw dataset. If the configured file does not exist,
    generates synthetic data and saves it to the expected path. Real datasets
    (data.source) are never replaced by synthetic data: a missing file is an
    error."""
    raw_path = Path(config["data"]["raw_path"])
    source = config["data"].get("source", "synthetic")
    if source == "give_me_some_credit":
        return load_give_me_some_credit(raw_path)
    if source != "synthetic":
        raise ValueError(f"Unknown data.source: {source}")
    if raw_path.exists():
        df = pd.read_csv(raw_path)
    else:
        print(f"[load] {raw_path} not found. Generating synthetic demo dataset...")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_data(seed=config["project"]["seed"])
        df.to_csv(raw_path, index=False)
        print(f"[load] Synthetic dataset saved to {raw_path}")
    return df


if __name__ == "__main__":
    cfg = load_config()
    data = load_raw_data(cfg)
    print(data.head())
    print(f"\nShape: {data.shape}")
    print(f"Default rate: {data['default_flag'].mean():.2%}")
