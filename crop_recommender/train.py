"""Train and save the crop recommender.

Usage:  python -m crop_recommender.train
"""

import argparse
from pathlib import Path

from .data import load_dataset
from .model import CropRecommender

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "crop_model.joblib")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    args = parser.parse_args(argv)

    df = load_dataset()
    print(f"Loaded {len(df):,} unique rows covering {df['label'].nunique()} crops.")
    rec = CropRecommender.train(df)
    m = rec.metrics
    print("\nCross-validation leaderboard (train split, 5 folds):")
    for row in m["leaderboard"]:
        print(f"  {row['model']:<22} {row['cv_mean']:.2%} ± {row['cv_std']:.2%}")
    print(f"\nSelected: {m['selected_model']}")
    print(f"Hold-out accuracy: {m['test_accuracy']:.2%}   macro F1: {m['test_macro_f1']:.2%}")
    rec.save(args.model, args.metrics)
    print(f"\nSaved model to {args.model} and metrics to {args.metrics}")


if __name__ == "__main__":
    main()
