# NYC Property Value Lab

An interactive Streamlit dashboard and notebook project for estimating New York City property sale prices from NYC Department of Finance Annualized Calendar Sales and PLUTO property records. The workflows join records by BBL, engineer 53 numeric inputs, model `log1p(sale_price)`, and compare models using chronological train, validation, and test periods.

## Project contents

- `app.py` — Streamlit dashboard for benchmark results, saved predictions, analysis, and supported interactive scenarios. Live Random Forest inference is disabled because its estimator is large; saved Random Forest results remain available.
- `notebooks/` — data preparation, EDA, Decision Tree, Random Forest, and boosting experiments.
- `python code/` — exported Python versions of model workflows.
- `dt_results/`, `random_forest_results/`, `boosting_results/` — saved figures, tables, predictions, run settings, summaries, and the smaller estimators used by the app. Large ZIP archives and the Random Forest estimator are not included.
- `classwise_test_metrics.csv` — held-out XGBoost metrics by property class.
- `ML.pdf`, `Topic7.pdf` — course rubric and project brief.

The dataset contains annualized NYC sales records joined to PLUTO attributes using BBL. The main benchmark uses sales from 2016–2022 for training, 2023 for validation, and 2024–2025 for final testing. Sales below $1,000 are excluded from the modeling sample. See the notebooks and saved result tables for the full methodology and limitations.

## Download the large files

The supplied Google Drive folder contains the prepared model dataset ZIP and the Random Forest model ZIP:

- [Google Drive folder with both ZIP files](https://drive.google.com/drive/folders/1qpsGhOSjyY1_lzPdQyviIDGBQEu25HVH?usp=drive_link)
- Download the prepared dataset ZIP beside `app.py` when you need to run dataset-backed live scenarios.
- Download the Random Forest ZIP only if you need the large saved estimator for separate analysis or retraining. The dashboard continues to show the saved Random Forest benchmark results without it.

Neither ZIP nor a Python virtual environment is needed to browse the saved benchmark results in the repository.

## Run the dashboard

Use Python 3.10 or later. From this folder, install the app dependencies and start Streamlit:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For a results-only run, the large dataset archive is not required. Dataset-backed live scenarios require the dataset ZIP downloaded from the Drive folder above.

## Reproduce the experiments

Open the notebooks in order: `Dataset_Creation.ipynb`, `EDA_PreProcessing.ipynb`, then the Decision Tree, Random Forest, and Boosting notebooks. Modeling notebooks may require the prepared dataset ZIP and can take substantial time and memory. Review each script's `ROOT` and `RESULTS_DIR` settings before running exported workflows in `python code/`.

## Limitations

These are educational scenario estimates based on historical numeric features, not professional appraisals. Predictive associations do not establish causal value. A chronological holdout better represents later-period prediction than a random split, but repeated parcels, feature availability at the sale date, changing market regimes, and uncertainty intervals deserve further review.

