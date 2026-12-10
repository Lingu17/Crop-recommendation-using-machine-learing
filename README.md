<p align="center">
  <img src="docs/assets/readme-hero.svg" alt="Crop Recommender — Read the soil. Pick the crop. Merge, explore, compare, predict." width="1200" />
</p>

<p align="center">
  <strong>Crop recommendation with machine learning.</strong><br />
  Recommend the most suitable crop from soil nutrients (N, P, K), pH, temperature, humidity and rainfall.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/scikit--learn-pipelines-F7931E?style=flat-square" alt="scikit-learn pipelines" />
  <img src="https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat-square" alt="Streamlit app" />
  <img src="https://img.shields.io/badge/Hold--out%20accuracy-92.7%25-16a34a?style=flat-square" alt="Hold-out accuracy 92.7 percent" />
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square" alt="pytest" />
</p>

<p align="center">
  <a href="#the-product">Product</a> ·
  <a href="#engineering-decisions">Engineering</a> ·
  <a href="#results">Results</a> ·
  <a href="#run-locally">Run locally</a> ·
  <a href="#creator">Creator</a>
</p>

---

## About

A machine-learning assistant that tells you which crops suit a field. Enter the soil nutrients (N, P, K), pH, temperature, humidity and rainfall, and it returns a ranked list of crops with a confidence score for each.

The model was chosen by cross-validation from several classifiers and reaches **92.7% accuracy on held-out data across 30 crops**. Around the prediction sits a Farm toolkit for the decisions that follow: converting acres, guntha and hectares, a fertilizer plan in bags of DAP, urea and MOP, pH correction advice, the water gap against the crop's needs, what-if scenarios for a dry or wet season, a climate shortlist, rotation partners, side-by-side crop comparison, a profit estimate, a field notebook and a downloadable report.

**Who it's for:** farmers, agriculture students and extension workers who want a quick, explainable second opinion.

**Note:** the recommendations are advisory. Local soil tests and expert advice should guide final decisions.

## The product

Choosing what to plant is usually based on habit or neighbours' choices, not on what the soil and climate actually support. A wrong choice costs a full season.

**Crop Recommender turns seven field measurements into a ranked shortlist of crops, and shows why each one fits.** It ships as a Streamlit web app, a command-line tool and a reproducible training pipeline, with the original exploratory notebook kept alongside.

| Capability | What you can do |
| :--- | :--- |
| **Top-k recommendations** | Enter N, P, K, temperature, humidity, pH and rainfall and get the 1–5 most likely crops with confidence scores. |
| **"Why this crop?"** | Each input is compared with the crop's typical range (25th–75th percentile) and marked *in range*, *below* or *above*. |
| **Sample scenarios** | Start from presets such as *Monsoon paddy field* or *Dry, warm upland* and adjust. |
| **Batch predictions** | Upload a CSV of many fields, get the best crop and confidence per row, download the results (invalid rows are flagged, not dropped). |
| **Crop explorer** | Box plots of every condition across all 30 crops, plus a per-crop profile table. |
| **Model report** | Cross-validation leaderboard, hold-out accuracy, macro F1 and per-crop precision/recall in the app. |
| **Input validation** | Missing, non-numeric or physically impossible values (e.g. pH 15) are rejected with a clear message. |
| **CLI** | `python -m crop_recommender.predict ...` prints the ranked crops in a terminal. |

### Farm toolkit

After a recommendation, the **Farm toolkit** tab turns it into a season plan for your actual field:

| # | Tool | What it does |
| :--- | :--- | :--- |
| 1 | **Fertilizer plan** | Gap between your soil N, P, K and the crop's typical level, converted into DAP, urea and MOP kilograms and 50 kg bags for your field (DAP's nitrogen is credited before urea). |
| 2 | **Soil pH advice** | Whether to raise pH (lime/dolomite) or lower it (gypsum, sulphur, organic matter) to reach the crop's range. |
| 3 | **Water budget** | Expected rain vs the crop's typical rainfall, as millimetres, litres and 10,000 L tanker loads for your area. |
| 4 | **Weather what-if** | The best crop and confidence if the season is 30 % drier or wetter, or 2 °C hotter or cooler. |
| 5 | **Climate shortlist** | Crops whose usual temperature, humidity and rainfall match yours, since nutrients can be corrected but climate cannot. |
| 6 | **Rotation partner** | The best-fitting nitrogen-fixing legumes for next season. |
| 7 | **Compare crops** | Typical conditions of up to five crops side by side. |
| 8 | **Profit & break-even** | Revenue, profit, margin, break-even price and break-even yield from your yield, price and cost per acre. |
| 9 | **Field notebook** | Save named fields with conditions, best crop and notes; download as CSV and load it again next season (invalid rows are skipped and counted). |
| 10 | **Field report** | A printable Markdown report with conditions, recommendations, reasons, fertilizer plan and water budget. |

Area works in hectares, acres, guntha, cents, square metres or square feet. The logic lives in [`crop_recommender/farm_tools.py`](crop_recommender/farm_tools.py) and is covered by `tests/test_farm_tools.py`. Results are planning estimates; confirm doses with a local soil test.

### A workflow you can follow

**Pick a preset → adjust the values → Recommend crops → read "Why rice?" → download the result, or switch to Batch predictions for a whole farm**

**Recommend → Farm toolkit → enter field area → buy the listed fertilizer bags → check the water budget and what-if table → save the field → download the field report**

## Engineering decisions

| Engineering problem | Implementation | Inspect the code |
| :--- | :--- | :--- |
| Two datasets spell crops differently (`Groundnut`/`groundnuts`, `Soyabeans`) | Labels are lower-cased and mapped to one name before training, so one crop is never split into two classes. | [`data.py`](crop_recommender/data.py) |
| Overlapping datasets leak rows between train and test | The merged data is deduplicated on the seven feature columns before any split. | [`data.py`](crop_recommender/data.py) |
| Scaling outside cross-validation leaks test statistics | Every candidate is a `Pipeline(StandardScaler → classifier)`, so the scaler is fit inside each fold. | [`model.py`](crop_recommender/model.py) |
| Picking the model on the test set overstates accuracy | Five candidates are ranked by stratified 5-fold CV on the training split; the hold-out split is scored once, after selection. | [`model.py`](crop_recommender/model.py) |
| A bare label isn't actionable | Per-crop quartiles are stored with the model and used to explain each recommendation. | [`model.py`](crop_recommender/model.py) |
| Saved models break across scikit-learn versions | The app loads `models/crop_model.joblib` and retrains automatically if it cannot be loaded. | [`app.py`](app.py) |

## Architecture

```mermaid
flowchart LR
    D[(data/crop_data1.csv<br/>data/crop_data2.csv)] --> C[clean + normalize labels<br/>+ deduplicate]
    C --> CV[5 candidate pipelines<br/>stratified 5-fold CV]
    CV --> S[best model<br/>hold-out evaluation]
    S --> M[(models/crop_model.joblib<br/>reports/metrics.json)]
    M --> APP[Streamlit app]
    M --> CLI[CLI predict]
    APP --> R[Top-k crops + explanation]
    APP --> B[Batch CSV scoring]
```

## Results

Generated by `python -m crop_recommender.train` (2,876 unique rows, 30 crops, 80/20 stratified split, `random_state=42`):

| Model | 5-fold CV accuracy |
| :--- | :--- |
| **Gaussian Naive Bayes** (selected) | **92.65% ± 0.69%** |
| SVM (RBF kernel) | 92.09% ± 0.81% |
| Random Forest | 89.78% ± 1.02% |
| Logistic Regression | 87.87% ± 0.81% |
| k-Nearest Neighbors | 87.35% ± 0.88% |

Hold-out scores for the selected model: **accuracy 92.71%**, weighted F1 90.89%, macro F1 82.98%. Full per-crop scores are in [`reports/metrics.json`](reports/metrics.json).

The gap between weighted and macro F1 comes from a few small, similar classes in the second dataset (*beans*, *cowpeas*, *peas*), which have under 10 test rows each; the well-represented crops score close to 100%.

<details>
<summary><strong>Scope and known limitations</strong></summary>

- Only the 30 crops in the two datasets can be recommended.
- The data has no region, season or soil-texture columns, so recommendations are agronomic hints, not field advice.
- Small classes (*beans*, *cowpeas*, *peas*) are recognised poorly and need more data.
- The original exploratory notebook compares ten classifiers on one split; the training pipeline above is the source of truth for the shipped model.

</details>

## Run locally

```bash
git clone https://github.com/Lingu17/Crop-recommendation-using-machine-learing.git
cd Crop-recommendation-using-machine-learing
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the app at [http://localhost:8501](http://localhost:8501). A trained model is included; to retrain and refresh the report:

```bash
python -m crop_recommender.train
```

**Command line:**

```bash
python -m crop_recommender.predict --N 90 --P 42 --K 43 --temperature 21 --humidity 82 --ph 6.5 --rainfall 203
# 1. rice           99.7%
```

**Tests and notebook:**

```bash
pip install -r requirements-dev.txt
python -m pytest
jupyter notebook notebooks/crop_recommendation.ipynb
```

## Project map

```text
Crop-recommendation-using-machine-learing/
├── app.py                         Streamlit app: recommend, farm toolkit, batch, explorer, model report
├── crop_recommender/
│   ├── data.py                    Loading, label normalization, dedupe, input validation
│   ├── model.py                   Candidate pipelines, CV selection, explain, batch, save/load
│   ├── farm_tools.py              Fertilizer, pH, water, what-if, rotation, profit, notebook, report
│   ├── train.py                   Training CLI → models/ and reports/
│   └── predict.py                 Prediction CLI
├── data/                          crop_data1.csv (2,200 rows), crop_data2.csv (1,796 rows)
├── models/crop_model.joblib       Trained model with crop profiles
├── reports/metrics.json           Leaderboard and hold-out metrics
├── notebooks/crop_recommendation.ipynb   Original EDA and model comparison
└── tests/                         pytest suite
```

## Creator

**Lingraj Malipatil** · [GitHub @Lingu17](https://github.com/Lingu17) · [LinkedIn](https://www.linkedin.com/in/lingraj-malipatil-a2735a241/)

---

<p align="center"><strong>Crop Recommender</strong><br />Read the soil. Pick the crop.</p>
