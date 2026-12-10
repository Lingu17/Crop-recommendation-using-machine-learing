import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crop_recommender.data import FEATURES, clean, load_dataset, normalize_label, validate_input  # noqa: E402
from crop_recommender.model import CropRecommender  # noqa: E402

RICE = dict(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)


@pytest.fixture(scope="module")
def rec():
    return CropRecommender.train(load_dataset(), cv_folds=3)


def test_labels_are_normalized():
    assert normalize_label(" Groundnuts ") == "groundnut"
    assert normalize_label("Soyabeans") == "soybean"
    df = load_dataset()
    assert df["label"].str.islower().all()
    assert not df.duplicated(subset=FEATURES).any()


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError):
        clean(pd.DataFrame({"N": [1]}))


@pytest.mark.parametrize("bad", [{**RICE, "ph": 15}, {**RICE, "humidity": "wet"}, {k: v for k, v in RICE.items() if k != "K"}])
def test_validate_input_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        validate_input(bad)


def test_model_is_accurate_and_recommends_rice(rec):
    assert rec.metrics["test_accuracy"] > 0.85
    top = rec.recommend(RICE, top_k=3)
    assert top[0]["crop"] == "rice"
    assert len(top) == 3
    assert top[0]["probability"] >= top[1]["probability"]


def test_explain_and_batch(rec):
    rows = rec.explain(RICE, "rice")
    assert {r["feature"] for r in rows} == set(FEATURES)
    batch = rec.recommend_batch(pd.DataFrame([RICE, {**RICE, "N": "x"}]))
    assert batch.loc[0, "recommended_crop"] == "rice"
    assert batch.loc[1, "recommended_crop"] == "invalid row"


def test_save_and_load_roundtrip(rec, tmp_path):
    path = tmp_path / "m.joblib"
    rec.save(path)
    again = CropRecommender.load(path)
    assert again.recommend(RICE)[0]["crop"] == "rice"
    assert again.profiles
