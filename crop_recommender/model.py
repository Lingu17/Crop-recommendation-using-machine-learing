"""Model selection, training, evaluation and persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import FEATURES, TARGET, validate_input

RANDOM_STATE = 42


def candidate_models() -> dict:
    """Every candidate is a full pipeline, so the scaler is fit inside each CV fold."""
    def pipe(est):
        return Pipeline([("scale", StandardScaler()), ("clf", est)])

    return {
        "gaussian_nb": pipe(GaussianNB()),
        "svm_rbf": pipe(CalibratedClassifierCV(SVC(C=10, gamma="scale", random_state=RANDOM_STATE), ensemble=False)),
        "logistic_regression": pipe(LogisticRegression(max_iter=2000)),
        "knn": pipe(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "random_forest": pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    }


def crop_profiles(df: pd.DataFrame) -> dict:
    """Per-crop quartiles of every feature, used to explain recommendations."""
    profiles = {}
    for crop, g in df.groupby(TARGET):
        profiles[crop] = {
            f: {k: round(float(g[f].quantile(q)), 2) for k, q in (("q25", 0.25), ("median", 0.5), ("q75", 0.75))}
            for f in FEATURES
        }
        profiles[crop]["rows"] = int(len(g))
    return profiles


@dataclass
class CropRecommender:
    pipeline: Pipeline
    model_name: str
    metrics: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)

    # ---------- training ----------
    @classmethod
    def train(cls, df: pd.DataFrame, test_size: float = 0.2, cv_folds: int = 5) -> "CropRecommender":
        X, y = df[FEATURES], df[TARGET]
        # Crops with too few rows cannot be stratified; they still train.
        counts = y.value_counts()
        stratify = y if counts.min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
        )

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        leaderboard = []
        for name, model in candidate_models().items():
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
            leaderboard.append({"model": name, "cv_mean": float(scores.mean()), "cv_std": float(scores.std())})
        leaderboard.sort(key=lambda r: r["cv_mean"], reverse=True)

        # Choose on cross-validation only; the test split is touched once, at the end.
        best_name = leaderboard[0]["model"]
        best = candidate_models()[best_name].fit(X_train, y_train)
        y_pred = best.predict(X_test)
        metrics = {
            "selected_model": best_name,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "n_classes": int(y.nunique()),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "test_weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "leaderboard": leaderboard,
            "per_class": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        }
        # Refit on all data for the shipped model.
        final = candidate_models()[best_name].fit(X, y)
        return cls(pipeline=final, model_name=best_name, metrics=metrics, profiles=crop_profiles(df))

    # ---------- inference ----------
    @property
    def classes(self) -> list[str]:
        return list(self.pipeline.classes_)

    def recommend(self, values: dict, top_k: int = 3) -> list[dict]:
        """Top-k crops with probabilities for one set of conditions."""
        clean = validate_input(values)
        X = pd.DataFrame([clean], columns=FEATURES)
        proba = self.pipeline.predict_proba(X)[0]
        order = np.argsort(proba)[::-1][: max(1, top_k)]
        return [{"crop": self.classes[i], "probability": float(proba[i])} for i in order]

    def recommend_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add best crop and confidence columns to a table of conditions."""
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")
        X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        bad = X.isna().any(axis=1)
        out = df.copy()
        out["recommended_crop"] = None
        out["confidence"] = np.nan
        if (~bad).any():
            proba = self.pipeline.predict_proba(X[~bad])
            best = proba.argmax(axis=1)
            out.loc[~bad, "recommended_crop"] = [self.classes[i] for i in best]
            out.loc[~bad, "confidence"] = proba.max(axis=1).round(4)
        out.loc[bad, "recommended_crop"] = "invalid row"
        return out

    def explain(self, values: dict, crop: str) -> list[dict]:
        """Compare the input with the crop's typical (interquartile) conditions."""
        clean = validate_input(values)
        prof = self.profiles.get(crop)
        if not prof:
            return []
        rows = []
        for f in FEATURES:
            lo, med, hi = prof[f]["q25"], prof[f]["median"], prof[f]["q75"]
            v = clean[f]
            status = "in range" if lo <= v <= hi else ("below" if v < lo else "above")
            rows.append({"feature": f, "value": v, "typical_low": lo, "typical_median": med,
                         "typical_high": hi, "status": status})
        return rows

    # ---------- persistence ----------
    def save(self, model_path: Path, metrics_path: Path | None = None) -> None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "model_name": self.model_name,
             "metrics": self.metrics, "profiles": self.profiles},
            model_path,
        )
        if metrics_path:
            metrics_path = Path(metrics_path)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_path: Path) -> "CropRecommender":
        blob = joblib.load(model_path)
        return cls(
            pipeline=blob["pipeline"], model_name=blob["model_name"],
            metrics=blob.get("metrics", {}), profiles=blob.get("profiles", {}),
        )
