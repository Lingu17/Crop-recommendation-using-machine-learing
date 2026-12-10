"""Crop Recommendation web app (Streamlit).

Run:  streamlit run app.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from crop_recommender import farm_tools as ft
from crop_recommender.data import FEATURE_LABELS, FEATURE_RANGES, FEATURES, load_dataset
from crop_recommender.model import CropRecommender

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "crop_model.joblib"

st.set_page_config(page_title="Crop Recommender", page_icon="🌱", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .hero h1 { margin-bottom: 0.2rem; }
    .hero p { color: #5b6b5f; font-size: 1.05rem; margin-top: 0; }
    .crop-card { border: 1px solid #d7e8da; border-radius: 14px; padding: 1rem 1.1rem;
                 background: linear-gradient(180deg, #f3fbf4 0%, #ffffff 100%); height: 100%; }
    .crop-card .rank { color: #2f7d3b; font-size: .8rem; font-weight: 700; letter-spacing: .08em; }
    .crop-card .name { font-size: 1.45rem; font-weight: 700; text-transform: capitalize; margin: .15rem 0; }
    .crop-card .conf { color: #4b5b4f; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Preparing the model...")
def get_model() -> CropRecommender:
    try:
        return CropRecommender.load(MODEL_PATH)
    except Exception:
        # Missing file or a model saved by an incompatible scikit-learn version: retrain.
        rec = CropRecommender.train(load_dataset())
        rec.save(MODEL_PATH, ROOT / "reports" / "metrics.json")
        return rec


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_dataset()


MODEL_NAMES = {
    "gaussian_nb": "Gaussian Naive Bayes",
    "svm_rbf": "SVM (RBF kernel)",
    "logistic_regression": "Logistic Regression",
    "knn": "k-Nearest Neighbors",
    "random_forest": "Random Forest",
}

SAMPLES = {
    "Custom": None,
    "Monsoon paddy field": dict(N=85, P=45, K=40, temperature=23.5, humidity=82, ph=6.4, rainfall=230),
    "Dry, warm upland": dict(N=25, P=60, K=20, temperature=29, humidity=45, ph=7.2, rainfall=55),
    "Cool orchard": dict(N=20, P=130, K=200, temperature=22, humidity=92, ph=5.9, rainfall=110),
}

rec = get_model()
data = get_data()

st.markdown(
    "<div class='hero'><h1>🌱 Crop Recommender</h1>"
    "<p>Enter soil nutrients and local climate to get the crops most likely to thrive, "
    "with the reasons behind each pick.</p></div>",
    unsafe_allow_html=True,
)

tab_rec, tab_tools, tab_batch, tab_explore, tab_model = st.tabs(
    ["Recommend", "Farm toolkit", "Batch predictions", "Crop explorer", "Model report"]
)
st.session_state.setdefault("notebook", [])

# ------------------------------------------------------------------ recommend
with tab_rec:
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("Field conditions")
        preset = st.selectbox("Start from a sample", list(SAMPLES), index=1)
        defaults = SAMPLES[preset] or {f: float(data[f].median()) for f in FEATURES}
        values = {}
        with st.form("conditions"):
            c1, c2 = st.columns(2)
            for i, f in enumerate(FEATURES):
                lo, hi = FEATURE_RANGES[f]
                col = c1 if i % 2 == 0 else c2
                values[f] = col.number_input(
                    FEATURE_LABELS[f], min_value=lo, max_value=hi,
                    value=float(defaults[f]), step=0.1 if f == "ph" else 1.0, key=f"{preset}-{f}",
                )
            top_k = st.slider("How many crops to show", 1, 5, 3)
            submitted = st.form_submit_button("Recommend crops", type="primary", width="stretch")

    with right:
        st.subheader("Recommendations")
        if not submitted and preset == "Custom":
            st.info("Set the conditions and press **Recommend crops**.")
        else:
            try:
                results = rec.recommend(values, top_k=top_k)
            except ValueError as exc:
                st.error(str(exc))
            else:
                cols = st.columns(len(results))
                for i, (col, r) in enumerate(zip(cols, results), 1):
                    col.markdown(
                        f"<div class='crop-card'><div class='rank'>#{i}</div>"
                        f"<div class='name'>{r['crop']}</div>"
                        f"<div class='conf'>{r['probability']:.1%} confidence</div></div>",
                        unsafe_allow_html=True,
                    )
                if results[0]["probability"] < 0.5:
                    st.warning("Low confidence: these conditions are unusual for every crop in the data.")

                best = results[0]["crop"]
                st.session_state["last"] = {"values": dict(values), "results": results}
                st.markdown(f"#### Why **{best}**?")
                rows = pd.DataFrame(rec.explain(values, best))
                rows["feature"] = rows["feature"].map(FEATURE_LABELS)
                in_range = int((rows["status"] == "in range").sum())
                st.caption(f"{in_range} of {len(rows)} conditions fall inside the typical range (25th–75th percentile) for {best}.")
                st.dataframe(
                    rows.rename(columns={
                        "feature": "Condition", "value": "Your value", "typical_low": "Typical low",
                        "typical_median": "Typical median", "typical_high": "Typical high", "status": "Status",
                    }),
                    hide_index=True, width="stretch",
                )
                st.download_button(
                    "Download this recommendation (CSV)",
                    pd.DataFrame(results).to_csv(index=False).encode(),
                    file_name="crop_recommendation.csv", mime="text/csv",
                )

# ------------------------------------------------------------------ farm toolkit
with tab_tools:
    last = st.session_state.get("last")
    if not last:
        st.info("Run a recommendation first: the toolkit plans around your field and the crop you pick.")
    else:
        crops = sorted(rec.profiles)
        values = last["values"]
        suggested = last["results"][0]["crop"]
        top = st.columns([1.2, 1, 1])
        crop = top[0].selectbox("Plan for crop", crops, index=crops.index(suggested),
                                help="Defaults to the top recommendation.")
        area = top[1].number_input("Field area", min_value=0.01, value=1.0, step=0.25)
        unit = top[2].selectbox("Unit", list(ft.AREA_UNITS), index=1)
        area_ha = ft.convert_area(area, unit, "hectare")
        prof = rec.profiles[crop]
        others = [f"{ft.convert_area(area, unit, u):,.2f} {u}" for u in ("hectare", "acre", "guntha", "cent") if u != unit]
        st.caption(f"{area:g} {unit} = " + " = ".join(others))

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("##### 1 · Fertilizer plan")
            target = {k: prof[k]["median"] for k in ("N", "P", "K")}
            plan = ft.fertilizer_plan(values, target, area_ha)
            if plan["nothing_needed"]:
                st.success(f"Soil N, P and K already meet the typical level for {crop}.")
            else:
                g = plan["gap_kg_per_ha"]
                st.write(f"To reach the typical level for **{crop}**: N +{g['N']:g}, P +{g['P']:g}, K +{g['K']:g} kg/ha.")
                needed = pd.DataFrame([p for p in plan["products"] if p["kg_total"] > 0])
                st.dataframe(needed[["product", "kg_per_ha", "kg_total", "bags_50kg"]].rename(columns={
                    "product": "Product", "kg_per_ha": "kg/ha", "kg_total": "Field kg", "bags_50kg": "Bags"}),
                    hide_index=True, width="stretch")
            st.caption("Assumes N, P (as P₂O₅) and K (as K₂O) in kg/ha from a soil test. Split nitrogen into 2–3 doses.")

            st.markdown("##### 2 · Soil pH")
            ph = ft.ph_advice(values["ph"], prof["ph"]["q25"], prof["ph"]["q75"])
            (st.success if ph["status"] == "ok" else st.warning)(ph["message"])

            st.markdown("##### 3 · Water budget")
            rain = st.number_input("Rain you expect this season (mm)", min_value=0.0, max_value=3500.0,
                                   value=float(values["rainfall"]), step=10.0)
            water = ft.water_gap(rain, prof["rainfall"]["median"], area_ha)
            if water["deficit_mm"]:
                st.warning(f"About {water['deficit_mm']:g} mm short of what {crop} usually gets: "
                           f"{water['litres']:,} litres of irrigation (≈ {water['tanker_loads_10k']} tankers of 10,000 L).")
            else:
                st.success(f"Expected rain covers {crop}'s typical {prof['rainfall']['median']:g} mm "
                           f"(surplus {water['surplus_mm']:g} mm — plan drainage if it is large).")

        with c2:
            st.markdown("##### 4 · Weather what-if")
            st.caption("Does the pick still hold if the season turns out drier, wetter, hotter or cooler?")
            whatif = pd.DataFrame(ft.what_if(rec, values))
            whatif["confidence"] = (whatif["confidence"] * 100).round(1)
            st.dataframe(whatif.rename(columns={
                "scenario": "Scenario", "best_crop": "Best crop", "confidence": "Confidence"}),
                hide_index=True, width="stretch",
                column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})

            st.markdown("##### 5 · What suits this climate?")
            shortlist = ft.climate_shortlist(rec.profiles, values)
            st.caption("Crops whose usual temperature, humidity and rainfall match yours. Soil nutrients can be corrected.")
            st.write(", ".join(f"**{r['crop']}**" for r in shortlist[:10]) or "No close climate match; try the what-if table.")

            st.markdown("##### 6 · Next-season rotation")
            partners = ft.rotation_partners(rec, values, crop)
            st.write("Nitrogen-fixing legumes that fit this field: " +
                     (", ".join(f"**{p['crop']}**" for p in partners) if partners else "none in the data."))

        st.divider()
        c3, c4 = st.columns(2, gap="large")
        with c3:
            st.markdown("##### 7 · Compare crops")
            pick = st.multiselect("Crops", crops, default=[c["crop"] for c in last["results"][:3]], max_selections=5)
            if pick:
                st.dataframe(ft.compare_crops(rec.profiles, pick), width="stretch")
        with c4:
            st.markdown("##### 8 · Profit & break-even")
            p1, p2, p3 = st.columns(3)
            yld = p1.number_input("Yield (quintal/acre)", min_value=0.0, value=20.0, step=1.0)
            price = p2.number_input("Price (₹/quintal)", min_value=0.0, value=2200.0, step=50.0)
            cost = p3.number_input("Cost (₹/acre)", min_value=0.0, value=25000.0, step=500.0)
            money = ft.profit_estimate(ft.convert_area(area, unit, "acre"), yld, price, cost)
            m1, m2, m3 = st.columns(3)
            m1.metric("Revenue", f"₹{money['revenue']:,.0f}")
            m2.metric("Profit", f"₹{money['profit']:,.0f}",
                      f"{money['margin_pct']:g}% margin" if money["margin_pct"] is not None else None)
            m3.metric("Break-even price", f"₹{money['breakeven_price']:,.0f}/q" if money["breakeven_price"] else "—")
            if money["breakeven_yield"] is not None:
                st.caption(f"You need at least {money['breakeven_yield']:g} quintal/acre at this price to cover costs.")

        st.divider()
        st.markdown("##### 9 · Field notebook")
        n1, n2 = st.columns([1, 2])
        field_name = n1.text_input("Field name", placeholder="e.g. North plot")
        notes = n2.text_input("Notes", placeholder="Soil test date, irrigation source, last crop…")
        best = last["results"][0]
        if st.button("Save this field", disabled=not field_name.strip()):
            st.session_state["notebook"].append(ft.field_record(field_name, values, best["crop"], best["probability"], notes))
            st.success(f"Saved {field_name.strip()}.")
        nb = st.session_state["notebook"]
        if nb:
            st.dataframe(pd.DataFrame(nb), hide_index=True, width="stretch")
        b1, b2 = st.columns(2)
        b1.download_button("Download notebook (CSV)", ft.notebook_to_csv(nb), "field_notebook.csv", "text/csv",
                           disabled=not nb, width="stretch")
        restore = b2.file_uploader("Load a saved notebook", type=["csv"], label_visibility="collapsed")
        if restore is not None and st.session_state.get("restored") != restore.file_id:
            try:
                loaded, skipped = ft.notebook_from_csv(restore.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["notebook"] = loaded
                st.session_state["restored"] = restore.file_id
                st.success(f"Loaded {len(loaded)} field(s)" + (f"; skipped {skipped} invalid row(s)." if skipped else "."))
                st.rerun()

        st.markdown("##### 10 · Field report")
        report = ft.field_report(field_name.strip() or "My field", values, last["results"],
                                 rec.explain(values, last["results"][0]["crop"]),
                                 ft.fertilizer_plan(values, {k: rec.profiles[best["crop"]][k]["median"] for k in ("N", "P", "K")}, area_ha),
                                 ft.water_gap(rain, rec.profiles[best["crop"]]["rainfall"]["median"], area_ha))
        st.download_button("Download field report (Markdown)", report.encode(), "field_report.md", "text/markdown")
        with st.expander("Preview report"):
            st.markdown(report)

# ------------------------------------------------------------------ batch
with tab_batch:
    st.subheader("Score many fields at once")
    st.write("Upload a CSV with the columns " + ", ".join(f"`{f}`" for f in FEATURES) + ".")
    template = data[FEATURES].sample(5, random_state=1).round(2)
    st.download_button("Download a template CSV", template.to_csv(index=False).encode(), "fields_template.csv", "text/csv")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            if len(df) > 10_000:
                st.error("Please upload at most 10,000 rows.")
            else:
                scored = rec.recommend_batch(df)
                st.success(f"Scored {len(scored):,} rows.")
                st.dataframe(scored, width="stretch", hide_index=True)
                st.download_button("Download results", scored.to_csv(index=False).encode(), "crop_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not score this file: {exc}")

# ------------------------------------------------------------------ explore
with tab_explore:
    st.subheader("Typical growing conditions by crop")
    feature = st.selectbox("Condition", FEATURES, format_func=FEATURE_LABELS.get)
    chart = (
        alt.Chart(data)
        .mark_boxplot(extent="min-max", color="#2f7d3b")
        .encode(
            x=alt.X(f"{feature}:Q", title=FEATURE_LABELS[feature]),
            y=alt.Y("label:N", title=None, sort=alt.EncodingSortField(field=feature, op="median")),
        )
        .properties(height=max(400, 18 * data["label"].nunique()))
    )
    st.altair_chart(chart, width="stretch")
    crop = st.selectbox("Crop profile", sorted(data["label"].unique()))
    prof = rec.profiles.get(crop, {})
    if prof:
        st.caption(f"{prof['rows']} training rows")
        st.dataframe(
            pd.DataFrame({FEATURE_LABELS[f]: prof[f] for f in FEATURES}).T.rename(
                columns={"q25": "25th pct", "median": "Median", "q75": "75th pct"}
            ),
            width="stretch",
        )

# ------------------------------------------------------------------ model
with tab_model:
    m = rec.metrics
    st.subheader("How the model was chosen")
    if m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected model", MODEL_NAMES.get(m["selected_model"], m["selected_model"]))
        c2.metric("Hold-out accuracy", f"{m['test_accuracy']:.1%}")
        c3.metric("Macro F1", f"{m['test_macro_f1']:.1%}")
        c4.metric("Crops", m["n_classes"])
        lb = pd.DataFrame(m["leaderboard"])
        lb["Model"] = lb["model"].map(MODEL_NAMES).fillna(lb["model"])
        lb["CV accuracy"] = lb["cv_mean"].map("{:.2%}".format)
        lb["Std. dev."] = lb["cv_std"].map("{:.2%}".format)
        st.markdown("**Cross-validation leaderboard** (stratified 5-fold, training split)")
        st.dataframe(lb[["Model", "CV accuracy", "Std. dev."]], hide_index=True, width="stretch")
        per = pd.DataFrame(m["per_class"]).T
        per = per.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg") if i in per.index])
        st.markdown("**Per-crop hold-out scores**")
        st.dataframe(per.sort_values("f1-score").round(3), width="stretch")
    st.caption("Candidates are compared with stratified 5-fold cross-validation on the training split; "
               "the hold-out split is used once, for the final scores. The shipped model is then refit on all data.")
