"""Crop Recommendation web app (Streamlit).

Run:  streamlit run app.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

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
    @media (prefers-color-scheme: dark) {
      .crop-card { background: #142017; border-color: #24402a; }
      .hero p, .crop-card .conf { color: #a9bdaf; }
    }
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

tab_rec, tab_batch, tab_explore, tab_model = st.tabs(
    ["Recommend", "Batch predictions", "Crop explorer", "Model report"]
)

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
            submitted = st.form_submit_button("Recommend crops", type="primary", use_container_width=True)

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
                    hide_index=True, use_container_width=True,
                )
                st.download_button(
                    "Download this recommendation (CSV)",
                    pd.DataFrame(results).to_csv(index=False).encode(),
                    file_name="crop_recommendation.csv", mime="text/csv",
                )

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
                st.dataframe(scored, use_container_width=True, hide_index=True)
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
    st.altair_chart(chart, use_container_width=True)
    crop = st.selectbox("Crop profile", sorted(data["label"].unique()))
    prof = rec.profiles.get(crop, {})
    if prof:
        st.caption(f"{prof['rows']} training rows")
        st.dataframe(
            pd.DataFrame({FEATURE_LABELS[f]: prof[f] for f in FEATURES}).T.rename(
                columns={"q25": "25th pct", "median": "Median", "q75": "75th pct"}
            ),
            use_container_width=True,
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
        st.dataframe(lb[["Model", "CV accuracy", "Std. dev."]], hide_index=True, use_container_width=True)
        per = pd.DataFrame(m["per_class"]).T
        per = per.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg") if i in per.index])
        st.markdown("**Per-crop hold-out scores**")
        st.dataframe(per.sort_values("f1-score").round(3), use_container_width=True)
    st.caption("Candidates are compared with stratified 5-fold cross-validation on the training split; "
               "the hold-out split is used once, for the final scores. The shipped model is then refit on all data.")
