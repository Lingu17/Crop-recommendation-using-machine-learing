"""Load, merge and clean the two crop datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_FILES = ("crop_data1.csv", "crop_data2.csv")

# The second dataset spells some crops differently from the first.
LABEL_ALIASES = {"groundnuts": "groundnut", "soyabeans": "soybean"}

# Physically plausible input ranges, used to validate user input.
FEATURE_RANGES = {
    "N": (0.0, 200.0),
    "P": (0.0, 200.0),
    "K": (0.0, 250.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 3500.0),
}

FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Relative humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}


def normalize_label(label: str) -> str:
    key = str(label).strip().lower()
    return LABEL_ALIASES.get(key, key)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, normalize labels, drop missing rows and duplicate readings."""
    missing = [c for c in [*FEATURES, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df[[*FEATURES, TARGET]].dropna().copy()
    df[TARGET] = df[TARGET].map(normalize_label)
    # Identical feature rows would leak between train and test splits.
    df = df.drop_duplicates(subset=FEATURES, keep="first")
    return df.reset_index(drop=True)


def load_dataset(paths=None) -> pd.DataFrame:
    paths = [Path(p) for p in paths] if paths else [DATA_DIR / f for f in DEFAULT_FILES]
    frames = [pd.read_csv(p) for p in paths]
    return clean(pd.concat(frames, ignore_index=True))


def validate_input(values: dict) -> dict:
    """Return the features as floats, raising ValueError for missing or out-of-range values."""
    out = {}
    for name in FEATURES:
        if name not in values:
            raise ValueError(f"Missing value for {name}")
        try:
            v = float(values[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        lo, hi = FEATURE_RANGES[name]
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
        out[name] = v
    return out
