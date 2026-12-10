import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crop_recommender import farm_tools as ft  # noqa: E402
from crop_recommender.model import CropRecommender  # noqa: E402

RICE = dict(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)


@pytest.fixture(scope="module")
def rec():
    return CropRecommender.load(Path(__file__).resolve().parents[1] / "models" / "crop_model.joblib")


def test_area_conversion():
    assert ft.convert_area(1, "acre", "guntha") == pytest.approx(40)
    assert ft.convert_area(1, "hectare", "acre") == pytest.approx(2.4711, rel=1e-4)
    assert ft.convert_area(100, "cent", "acre") == pytest.approx(1)
    assert ft.per_hectare_to_per_acre(100) == pytest.approx(40.47, rel=1e-3)
    with pytest.raises(ValueError):
        ft.convert_area(1, "bigha", "acre")


def test_fertilizer_plan_credits_dap_nitrogen():
    plan = ft.fertilizer_plan({"N": 40, "P": 20, "K": 50}, {"N": 80, "P": 66, "K": 80}, area_ha=2)
    assert plan["gap_kg_per_ha"] == {"N": 40, "P": 46, "K": 30}
    by = {p["product"].split()[0]: p for p in plan["products"]}
    assert by["DAP"]["kg_per_ha"] == 100  # 46 / 0.46
    assert by["Urea"]["kg_per_ha"] == pytest.approx((40 - 18) / 0.46, abs=0.1)  # DAP already gave 18 kg N
    assert by["MOP"]["kg_total"] == 100  # 30 / 0.6 × 2 ha
    assert by["MOP"]["bags_50kg"] == 2
    none = ft.fertilizer_plan({"N": 100, "P": 100, "K": 100}, {"N": 80, "P": 60, "K": 40}, 1)
    assert none["nothing_needed"] and all(p["kg_total"] == 0 for p in none["products"])
    with pytest.raises(ValueError):
        ft.fertilizer_plan({"N": 1, "P": 1, "K": 1}, {"N": 1, "P": 1, "K": 1}, 0)


def test_ph_and_water():
    assert ft.ph_advice(6.5, 6, 7)["status"] == "ok"
    assert ft.ph_advice(5.0, 6, 7)["status"] == "too acidic"
    assert ft.ph_advice(8.2, 6, 7)["status"] == "too alkaline"
    w = ft.water_gap(150, 200, 1.5)
    assert (w["deficit_mm"], w["litres"], w["tanker_loads_10k"]) == (50, 750_000, 75)
    assert ft.water_gap(300, 200, 1)["surplus_mm"] == 100


def test_what_if_and_rotation(rec):
    rows = ft.what_if(rec, RICE)
    assert [r["scenario"] for r in rows] == list(ft.SCENARIOS)
    assert rows[0]["best_crop"] == "rice"
    partners = ft.rotation_partners(rec, RICE, "rice")
    assert 1 <= len(partners) <= 3
    assert all(p["crop"] in ft.LEGUMES for p in partners)
    assert ft.what_if(rec, {**RICE, "rainfall": 3400})[2]["best_crop"]  # clamped, no error


def test_climate_shortlist_and_compare(rec):
    short = ft.climate_shortlist(rec.profiles, {"temperature": 23, "humidity": 82, "rainfall": 230})
    names = [r["crop"] for r in short]
    assert "rice" in names[:5]
    assert all(r["distance"] >= 0 for r in short)
    table = ft.compare_crops(rec.profiles, ["rice", "maize", "unknown"])
    assert list(table.columns) == ["rice", "maize"]


def test_profit_estimate():
    p = ft.profit_estimate(area_acres=2, yield_q_per_acre=20, price_per_q=2000, cost_per_acre=25_000)
    assert p["revenue"] == 80_000 and p["cost"] == 50_000 and p["profit"] == 30_000
    assert p["breakeven_price"] == 1250 and p["breakeven_yield"] == 12.5
    with pytest.raises(ValueError):
        ft.profit_estimate(0, 1, 1, 1)


def test_notebook_round_trip_and_report():
    r = ft.field_record("North plot", RICE, "rice", 0.91234, "near canal", day=date(2026, 6, 1))
    assert r["confidence"] == 0.912
    bad = {**r, "ph": 20}
    records, skipped = ft.notebook_from_csv(ft.notebook_to_csv([r, bad]))
    assert skipped == 1 and records[0]["field"] == "North plot" and records[0]["date"] == "2026-06-01"
    with pytest.raises(ValueError):
        ft.notebook_from_csv(b"a,b\n1,2\n")
    with pytest.raises(ValueError):
        ft.field_record(" ", RICE, "rice", 0.5)
    report = ft.field_report("North plot", RICE, [{"crop": "rice", "probability": 0.9}],
                             [{"feature": "ph", "value": 6.5, "status": "in range", "typical_low": 6, "typical_high": 7}],
                             ft.fertilizer_plan({"N": 0, "P": 0, "K": 0}, {"N": 46, "P": 0, "K": 0}, 1), ft.water_gap(150, 200, 1))
    assert "# Field report: North plot" in report and "Urea" in report and "50 mm" in report
