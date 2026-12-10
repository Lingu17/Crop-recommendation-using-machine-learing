"""Everyday farm planning tools built on the crop profiles and the trained model.

Everything here is plain arithmetic on the user's numbers and the per-crop
quartiles learned from the dataset. The results are planning estimates, not a
replacement for a local soil-test lab or agronomist.
"""

from __future__ import annotations

import io
import math
from datetime import date

import pandas as pd

from .data import FEATURE_LABELS, FEATURE_RANGES, FEATURES, validate_input

# ---------------------------------------------------------------- area units

AREA_UNITS = {  # hectares per unit
    "hectare": 1.0,
    "acre": 0.40468564224,
    "guntha": 0.40468564224 / 40,
    "cent": 0.40468564224 / 100,
    "square metre": 0.0001,
    "square foot": 0.09290304 / 10_000,
}


def convert_area(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit not in AREA_UNITS or to_unit not in AREA_UNITS:
        raise ValueError("Unknown area unit")
    if value < 0:
        raise ValueError("Area cannot be negative")
    return value * AREA_UNITS[from_unit] / AREA_UNITS[to_unit]


def per_hectare_to_per_acre(rate: float) -> float:
    """A rate in kg/ha expressed in kg/acre."""
    return rate * AREA_UNITS["acre"]


# ---------------------------------------------------------------- fertilizer

# Nutrient content of common straight and complex fertilizers (fraction by weight).
UREA_N = 0.46
DAP_N, DAP_P = 0.18, 0.46
MOP_K = 0.60
BAG_KG = 50


def fertilizer_plan(current: dict, target: dict, area_ha: float) -> dict:
    """Urea / DAP / MOP needed to lift soil N, P, K to the crop's typical (median) level.

    `current` and `target` are kg/ha of N, P (as P2O5) and K (as K2O). DAP is used for
    phosphorus first and its nitrogen is credited before urea is added.
    """
    if area_ha <= 0:
        raise ValueError("Field area must be greater than zero")
    gap = {k: round(max(0.0, float(target[k]) - float(current[k])), 1) for k in ("N", "P", "K")}
    dap = gap["P"] / DAP_P
    urea = max(0.0, gap["N"] - dap * DAP_N) / UREA_N
    mop = gap["K"] / MOP_K
    products = []
    for name, per_ha, supplies in (
        ("DAP (18-46-0)", dap, "phosphorus + some nitrogen"),
        ("Urea (46-0-0)", urea, "nitrogen"),
        ("MOP (0-0-60)", mop, "potassium"),
    ):
        total = per_ha * area_ha
        products.append({
            "product": name,
            "supplies": supplies,
            "kg_per_ha": round(per_ha, 1),
            "kg_total": round(total, 1),
            "bags_50kg": math.ceil(total / BAG_KG * 2) / 2 if total > 0 else 0.0,  # nearest half bag up
        })
    return {"gap_kg_per_ha": gap, "products": products, "nothing_needed": not any(gap.values())}


# ---------------------------------------------------------------- soil pH

def ph_advice(ph: float, low: float, high: float) -> dict:
    """Which way to move soil pH to reach the crop's typical range."""
    if low <= ph <= high:
        return {"status": "ok", "message": f"pH {ph:g} is inside the typical {low:g}–{high:g} range. No correction needed."}
    if ph < low:
        return {
            "status": "too acidic",
            "message": (f"pH {ph:g} is below the typical {low:g}–{high:g}. Raise it with agricultural lime "
                        "(or dolomite if magnesium is low), worked in a few weeks before sowing. "
                        "The dose depends on soil texture, so ask for a lime-requirement test."),
        }
    return {
        "status": "too alkaline",
        "message": (f"pH {ph:g} is above the typical {low:g}–{high:g}. Lower it gradually with gypsum or "
                    "elemental sulphur and plenty of organic matter (compost, green manure)."),
    }


# ---------------------------------------------------------------- water

LITRES_PER_MM_PER_HA = 10_000  # 1 mm of water over 1 ha is 10 m³


def water_gap(expected_rain_mm: float, crop_rain_mm: float, area_ha: float) -> dict:
    """Irrigation needed to make up the difference between expected and typical rainfall."""
    if expected_rain_mm < 0 or area_ha <= 0:
        raise ValueError("Rainfall must be ≥ 0 and area > 0")
    diff = crop_rain_mm - expected_rain_mm
    deficit = max(0.0, diff)
    return {
        "deficit_mm": round(deficit, 1),
        "surplus_mm": round(max(0.0, -diff), 1),
        "litres": round(deficit * LITRES_PER_MM_PER_HA * area_ha),
        "tanker_loads_10k": math.ceil(deficit * LITRES_PER_MM_PER_HA * area_ha / 10_000) if deficit else 0,
    }


# ---------------------------------------------------------------- what-if weather

SCENARIOS = {
    "As entered": {},
    "Drier season (−30% rain)": {"rainfall": 0.7},
    "Wetter season (+30% rain)": {"rainfall": 1.3},
    "Hotter (+2 °C)": {"temperature": +2},
    "Cooler (−2 °C)": {"temperature": -2},
}


def _apply(values: dict, change: dict) -> dict:
    out = dict(values)
    for f, c in change.items():
        out[f] = out[f] * c if f == "rainfall" else out[f] + c
        lo, hi = FEATURE_RANGES[f]
        out[f] = min(hi, max(lo, out[f]))
    return out


def what_if(rec, values: dict) -> list[dict]:
    """Best crop under a few weather scenarios, to see how robust a pick is."""
    values = validate_input(values)
    rows = []
    for name, change in SCENARIOS.items():
        best = rec.recommend(_apply(values, change), top_k=1)[0]
        rows.append({"scenario": name, "best_crop": best["crop"], "confidence": round(best["probability"], 3)})
    return rows


# ---------------------------------------------------------------- climate shortlist

CLIMATE = ("temperature", "humidity", "rainfall")


def climate_shortlist(profiles: dict, climate: dict, tolerance: float = 0.5) -> list[dict]:
    """Crops whose typical climate matches yours, ignoring soil nutrients (which can be corrected).

    A value fits when it is within the crop's interquartile range widened by `tolerance` × IQR.
    """
    out = []
    for crop, prof in profiles.items():
        fits, score = 0, 0.0
        for f in CLIMATE:
            lo, med, hi = prof[f]["q25"], prof[f]["median"], prof[f]["q75"]
            iqr = max(hi - lo, 1e-6)
            v = float(climate[f])
            if lo - tolerance * iqr <= v <= hi + tolerance * iqr:
                fits += 1
            score += abs(v - med) / iqr
        if fits == len(CLIMATE):
            out.append({"crop": crop, "distance": round(score / len(CLIMATE), 2)})
    return sorted(out, key=lambda r: r["distance"])


# ---------------------------------------------------------------- rotation

LEGUMES = {
    "beans", "blackgram", "chickpea", "cowpeas", "groundnut", "kidneybeans", "lentil",
    "mothbeans", "mungbean", "peas", "pigeonpeas", "soybean",
}


def rotation_partners(rec, values: dict, current_crop: str, n: int = 3) -> list[dict]:
    """Best-fitting nitrogen-fixing legumes for the next season (excluding the current crop)."""
    ranked = rec.recommend(values, top_k=len(rec.classes))
    picks = [r for r in ranked if r["crop"] in LEGUMES and r["crop"] != current_crop]
    return [{"crop": r["crop"], "fit": round(r["probability"], 3)} for r in picks[:n]]


# ---------------------------------------------------------------- compare

def compare_crops(profiles: dict, crops: list[str]) -> pd.DataFrame:
    """Typical (median) conditions of several crops side by side."""
    rows = {}
    for c in crops:
        if c in profiles:
            rows[c] = {FEATURE_LABELS[f]: profiles[c][f]["median"] for f in FEATURES}
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- money

def profit_estimate(area_acres: float, yield_q_per_acre: float, price_per_q: float, cost_per_acre: float) -> dict:
    """Revenue, profit and break-even points for one season."""
    for name, v in (("area", area_acres), ("yield", yield_q_per_acre), ("price", price_per_q), ("cost", cost_per_acre)):
        if v < 0:
            raise ValueError(f"{name} cannot be negative")
    if area_acres == 0:
        raise ValueError("area must be greater than zero")
    revenue = area_acres * yield_q_per_acre * price_per_q
    cost = area_acres * cost_per_acre
    return {
        "revenue": round(revenue, 2),
        "cost": round(cost, 2),
        "profit": round(revenue - cost, 2),
        "margin_pct": round((revenue - cost) / revenue * 100, 1) if revenue else None,
        "breakeven_price": round(cost_per_acre / yield_q_per_acre, 2) if yield_q_per_acre else None,
        "breakeven_yield": round(cost_per_acre / price_per_q, 2) if price_per_q else None,
    }


# ---------------------------------------------------------------- field notebook

NOTEBOOK_COLUMNS = ["field", "date", *FEATURES, "best_crop", "confidence", "notes"]


def field_record(name: str, values: dict, best_crop: str, confidence: float, notes: str = "", day: date | None = None) -> dict:
    name = str(name).strip()
    if not name:
        raise ValueError("Give the field a name")
    clean = validate_input(values)
    return {"field": name[:60], "date": (day or date.today()).isoformat(), **clean,
            "best_crop": best_crop, "confidence": round(float(confidence), 3), "notes": str(notes)[:200]}


def notebook_to_csv(records: list[dict]) -> bytes:
    return pd.DataFrame(records, columns=NOTEBOOK_COLUMNS).to_csv(index=False).encode()


def notebook_from_csv(data: bytes) -> tuple[list[dict], int]:
    """Load records saved earlier; rows with missing or out-of-range values are skipped and counted."""
    df = pd.read_csv(io.BytesIO(data))
    missing = [c for c in ("field", *FEATURES) if c not in df.columns]
    if missing:
        raise ValueError(f"Not a field notebook: missing {missing}")
    records, skipped = [], 0
    for row in df.to_dict("records"):
        try:
            rec = field_record(row["field"], row, str(row.get("best_crop", "") or ""), float(row.get("confidence") or 0),
                               "" if pd.isna(row.get("notes")) else row.get("notes", ""),
                               date.fromisoformat(str(row.get("date"))) if row.get("date") and not pd.isna(row.get("date")) else None)
        except (ValueError, TypeError):
            skipped += 1
            continue
        records.append(rec)
    return records, skipped


def field_report(name: str, values: dict, results: list[dict], explain_rows: list[dict],
                 plan: dict | None = None, water: dict | None = None) -> str:
    """A plain-text (Markdown) report to print or share."""
    best = results[0]
    lines = [f"# Field report: {name or 'My field'}", f"Date: {date.today().isoformat()}", "",
             "## Conditions"]
    lines += [f"- {FEATURE_LABELS[f]}: {values[f]:g}" for f in FEATURES]
    lines += ["", "## Recommended crops"]
    lines += [f"{i}. {r['crop']} — {r['probability']:.1%} confidence" for i, r in enumerate(results, 1)]
    lines += ["", f"## Why {best['crop']}"]
    lines += [f"- {FEATURE_LABELS[r['feature']]}: {r['value']:g} ({r['status']}; typical {r['typical_low']:g}–{r['typical_high']:g})"
              for r in explain_rows]
    if plan:
        lines += ["", "## Fertilizer plan"]
        if plan["nothing_needed"]:
            lines.append("- Soil N, P and K already meet the typical level for this crop.")
        lines += [f"- {p['product']}: {p['kg_total']:g} kg ({p['bags_50kg']:g} bags of 50 kg)" for p in plan["products"] if p["kg_total"] > 0]
    if water:
        lines += ["", "## Water"]
        lines.append(f"- Rainfall shortfall: {water['deficit_mm']:g} mm (about {water['litres']:,} litres of irrigation)"
                     if water["deficit_mm"] else f"- Expected rain covers the crop's typical need (surplus {water['surplus_mm']:g} mm).")
    lines += ["", "_Planning estimate from a model trained on public crop data. Confirm with a local soil test._"]
    return "\n".join(lines) + "\n"
