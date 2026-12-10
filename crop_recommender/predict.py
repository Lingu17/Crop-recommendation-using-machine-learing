"""Command-line prediction.

Example:
    python -m crop_recommender.predict --N 90 --P 42 --K 43 --temperature 21 \
        --humidity 82 --ph 6.5 --rainfall 203
"""

import argparse
from pathlib import Path

from .data import FEATURES
from .model import CropRecommender

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "crop_model.joblib"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Recommend crops for given soil and climate conditions.")
    for f in FEATURES:
        parser.add_argument(f"--{f}", type=float, required=True)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    rec = CropRecommender.load(args.model)
    values = {f: getattr(args, f) for f in FEATURES}
    for i, r in enumerate(rec.recommend(values, top_k=args.top), 1):
        print(f"{i}. {r['crop']:<14} {r['probability']:.1%}")


if __name__ == "__main__":
    main()
