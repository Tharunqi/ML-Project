# %% [Notebook cell 3]
import time, json, pickle, shutil, zipfile, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from IPython.display import display
from scipy.sparse import load_npz
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
import sklearn

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
plt.style.use("seaborn-v0_8-whitegrid")

# ---- run settings -------------------------------------------------------
QUICK_MODE = False          # True = tiny settings for a smoke test
N_NUMERIC = 53
PRICE_FLOOR = 1_000

if QUICK_MODE:
    TUNING_SAMPLE_MAX, CV_SPLITS = 5_000, 2
    STUDY_ROWS_MAX, PERM_ROWS, PERM_REPEATS = 5_000, 500, 2
else:
    TUNING_SAMPLE_MAX, CV_SPLITS = 20_000, 3
    STUDY_ROWS_MAX, PERM_ROWS, PERM_REPEATS = 25_000, 3_000, 3

# ---- results folder -----------------------------------------------------
RESULTS_DIR = Path("/content/dt_results")          # change if not in Colab
for sub in ("figures", "tables", "models", "predictions"):
    (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)

T0 = time.perf_counter()
def log(msg): print(f"[{(time.perf_counter()-T0)/60:5.1f} min] {msg}", flush=True)
def save_table(df, name, index=False):
    df.to_csv(RESULTS_DIR / "tables" / f"{name}.csv", index=index)
def save_fig(fig, name):
    fig.savefig(RESULTS_DIR / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")

FMT = {"Log MAE": "{:.4f}", "Log RMSE": "{:.4f}", "Log R2": "{:.4f}",
       "Dollar MAE": "${:,.0f}", "Dollar RMSE": "${:,.0f}", "Dollar R2": "{:.4f}",
       "MdAPE": "{:.1%}", "Within 10%": "{:.1%}", "Within 20%": "{:.1%}"}
def show(df):
    display(df.style.format({k: v for k, v in FMT.items() if k in df.columns}))

print("sklearn", sklearn.__version__, "| QUICK_MODE =", QUICK_MODE)

# %% [Notebook cell 5]
# ---------- Robust data loading for Colab ----------
from pathlib import Path
from scipy.sparse import load_npz
import numpy as np
import zipfile

N_NUMERIC = 53

# 1. Possible places the files might be
candidates = [
    Path("/content"),
    Path("/content/real_estate_model_data"),
    Path("/content/real_estate_model_data/real_estate_model_data"),
]

DATA_DIR = None

# 2. Look for the files directly
for p in candidates:
    if (p / "X_train.npz").exists():
        DATA_DIR = p
        break

# 3. If not found, try to extract the zip
if DATA_DIR is None:
    zip_candidates = list(Path("/content").glob("*.zip"))
    if not zip_candidates:
        from google.colab import files
        print("Please upload real_estate_model_data.zip ...")
        uploaded = files.upload()
        zip_candidates = [Path("/content") / name for name in uploaded.keys()]

    zip_path = zip_candidates[0]
    print(f"Extracting {zip_path} ...")
    extract_dir = Path("/content/real_estate_model_data")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)

    # Find where X_train.npz actually landed (handles nested folders)
    found = list(extract_dir.rglob("X_train.npz"))
    if not found:
        raise FileNotFoundError("X_train.npz not found after extraction")
    DATA_DIR = found[0].parent

print("Using data from:", DATA_DIR)

# 4. Load everything
X_train = load_npz(DATA_DIR / "X_train.npz")[:, :N_NUMERIC].tocsr()
X_val   = load_npz(DATA_DIR / "X_val.npz")[:, :N_NUMERIC].tocsr()
X_test  = load_npz(DATA_DIR / "X_test.npz")[:, :N_NUMERIC].tocsr()

y_train_all = np.load(DATA_DIR / "y_train.npy")
y_val_all   = np.load(DATA_DIR / "y_val.npy")
y_test_all  = np.load(DATA_DIR / "y_test.npy")

feature_names = np.load(DATA_DIR / "feature_names.npy", allow_pickle=True)[:N_NUMERIC]

print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")
print("Features:", ", ".join(map(str, feature_names[:8])), "...")

# %% [Notebook cell 7]
train_mask = y_train_all >= PRICE_FLOOR
val_mask   = y_val_all   >= PRICE_FLOOR
test_mask  = y_test_all  >= PRICE_FLOOR

X_train, y_train = X_train[train_mask], y_train_all[train_mask].astype(float)
X_val,   y_val   = X_val[val_mask],     y_val_all[val_mask].astype(float)
X_test,  y_test  = X_test[test_mask],   y_test_all[test_mask].astype(float)

split_summary = pd.DataFrame({
    "Split": ["Train (2016-2022)", "Validation (2023)", "Test (2024-2025)"],
    "Rows before filter": [len(y_train_all), len(y_val_all), len(y_test_all)],
    "Removed (< $1,000)": [(~train_mask).sum(), (~val_mask).sum(), (~test_mask).sum()],
    "Rows used": [len(y_train), len(y_val), len(y_test)]
})
display(split_summary)
save_table(split_summary, "01_split_summary")

# %% [Notebook cell 9]
y_train_log = np.log1p(y_train)
y_val_log   = np.log1p(y_val)
y_test_log  = np.log1p(y_test)

X_train_num = X_train.toarray().astype(np.float32)
X_val_num   = X_val.toarray().astype(np.float32)
X_test_num  = X_test.toarray().astype(np.float32)

train_medians = np.nanmedian(np.where(np.isfinite(X_train_num), X_train_num, np.nan), axis=0)
train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)

def clean_numeric(X):
    return np.where(np.isfinite(X), X, train_medians).astype(np.float32)

X_train_num, X_val_num, X_test_num = map(clean_numeric, (X_train_num, X_val_num, X_test_num))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(y_train, bins=60, color="#4472C4", edgecolor="none")
axes[0].set(title="Sale price ($)", xlabel="Sale price", ylabel="Count")
axes[0].set_xlim(0, np.percentile(y_train, 99))
axes[1].hist(y_train_log, bins=60, color="#ED7D31", edgecolor="none")
axes[1].set(title="log1p(sale price)", xlabel="log1p(price)", ylabel="Count")
plt.tight_layout()
save_fig(fig, "01_target_distributions")
plt.show()

# %% [Notebook cell 11]
pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
pca.fit(X_train_num)
n_comp = pca.n_components_
print(f"Components retained: {n_comp}  |  Variance explained: {pca.explained_variance_ratio_.sum():.4f}")

cum = np.cumsum(pca.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(cum)+1), cum, marker="o", ms=3)
ax.axhline(0.95, color="red", ls="--", label="95 %")
ax.set(xlabel="Number of components", ylabel="Cumulative explained variance",
       title="PCA cumulative variance (training numeric features)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig(fig, "02_pca_cumulative_variance")
plt.show()

X_train_pca = pca.transform(X_train_num)
X_val_pca   = pca.transform(X_val_num)
X_test_pca  = pca.transform(X_test_num)

# %% [Notebook cell 13]
rng = np.random.RandomState(RANDOM_STATE)
n_tune = min(TUNING_SAMPLE_MAX, len(y_train_log))
tune_idx = rng.choice(len(y_train_log), n_tune, replace=False)

param_dist = {
    "max_depth": [8, 10, 12, 15, 18, 22, None],
    "min_samples_leaf": [20, 50, 100, 200, 500],
    "min_samples_split": [50, 100, 200, 500],
    "max_features": [0.5, 0.7, 1.0, "sqrt"]
}

base = DecisionTreeRegressor(random_state=RANDOM_STATE)
search = RandomizedSearchCV(
    base, param_distributions=param_dist,
    n_iter=24 if not QUICK_MODE else 6,
    cv=KFold(CV_SPLITS, shuffle=True, random_state=RANDOM_STATE),
    scoring="neg_root_mean_squared_error",
    n_jobs=-1, random_state=RANDOM_STATE, verbose=1
)
log("Starting DT hyper-parameter search ...")
search.fit(X_train_num[tune_idx], y_train_log[tune_idx])
best_params = search.best_params_
print("Best params:", best_params)
print("Best CV RMSE (log):", -search.best_score_)
save_table(pd.DataFrame([best_params]), "02_best_params")

# %% [Notebook cell 15]
def metrics_log_dollar(y_true_log, pred_log):
    # log space
    mae_l  = mean_absolute_error(y_true_log, pred_log)
    rmse_l = np.sqrt(mean_squared_error(y_true_log, pred_log))
    r2_l   = r2_score(y_true_log, pred_log)
    # dollar space
    y_d = np.expm1(y_true_log)
    p_d = np.maximum(0, np.expm1(pred_log))
    mae_d  = mean_absolute_error(y_d, p_d)
    rmse_d = np.sqrt(mean_squared_error(y_d, p_d))
    r2_d   = r2_score(y_d, p_d)
    mdape  = np.median(np.abs((y_d - p_d) / np.maximum(y_d, 1)))
    within10 = np.mean(np.abs((y_d - p_d) / np.maximum(y_d, 1)) <= 0.10)
    within20 = np.mean(np.abs((y_d - p_d) / np.maximum(y_d, 1)) <= 0.20)
    return {
        "Log MAE": mae_l, "Log RMSE": rmse_l, "Log R2": r2_l,
        "Dollar MAE": mae_d, "Dollar RMSE": rmse_d, "Dollar R2": r2_d,
        "MdAPE": mdape, "Within 10%": within10, "Within 20%": within20
    }

# ---- Original 53 ----
dt_orig = DecisionTreeRegressor(**best_params, random_state=RANDOM_STATE)
t0 = time.perf_counter()
dt_orig.fit(X_train_num, y_train_log)
fit_time_orig = time.perf_counter() - t0
pred_val_orig = dt_orig.predict(X_val_num)
m_orig = metrics_log_dollar(y_val_log, pred_val_orig)
m_orig["Model"] = "DT Original-53"
m_orig["Fit time (s)"] = fit_time_orig
m_orig["Nodes"] = dt_orig.tree_.node_count

# ---- PCA ----
dt_pca = DecisionTreeRegressor(**best_params, random_state=RANDOM_STATE)
t0 = time.perf_counter()
dt_pca.fit(X_train_pca, y_train_log)
fit_time_pca = time.perf_counter() - t0
pred_val_pca = dt_pca.predict(X_val_pca)
m_pca = metrics_log_dollar(y_val_log, pred_val_pca)
m_pca["Model"] = "DT PCA"
m_pca["Fit time (s)"] = fit_time_pca
m_pca["Nodes"] = dt_pca.tree_.node_count

val_compare = pd.DataFrame([m_orig, m_pca])
cols = ["Model", "Log RMSE", "Log MAE", "Log R2", "Dollar MAE", "Dollar RMSE", "Dollar R2", "MdAPE", "Within 10%", "Within 20%", "Fit time (s)", "Nodes"]
val_compare = val_compare[cols]
print("=== Validation comparison ===")
show(val_compare)
save_table(val_compare, "03_validation_comparison")

# choose best by Log RMSE
best_name = val_compare.loc[val_compare["Log RMSE"].idxmin(), "Model"]
print(f"\nSelected configuration: {best_name}")

# %% [Notebook cell 17]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, pred, title in zip(axes, [pred_val_orig, pred_val_pca], ["DT Original-53", "DT PCA"]):
    y_d = np.expm1(y_val_log)
    p_d = np.maximum(0, np.expm1(pred))
    idx = rng.choice(len(y_d), min(4000, len(y_d)), replace=False)
    ax.scatter(y_d[idx], p_d[idx], alpha=0.25, s=8, color="#4472C4")
    lim = [0, np.percentile(y_d, 99)]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="Actual ($)", ylabel="Predicted ($)", title=title)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig(fig, "03_pred_vs_actual_val")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, pred, title in zip(axes, [pred_val_orig, pred_val_pca], ["DT Original-53", "DT PCA"]):
    resid = np.expm1(pred) - np.expm1(y_val_log)
    ax.hist(resid, bins=80, color="#70AD47", edgecolor="none")
    ax.axvline(0, color="red", ls="--")
    ax.set_title(title)
    ax.set_xlabel("Residual ($)")
    ax.set_xlim(np.percentile(resid, 1), np.percentile(resid, 99))
plt.tight_layout()
save_fig(fig, "04_residuals_val")
plt.show()

# %% [Notebook cell 19]
imp = pd.Series(dt_orig.feature_importances_, index=feature_names).sort_values(ascending=False)
imp_df = imp.head(20).reset_index()
imp_df.columns = ["Feature", "Importance"]
display(imp_df)
save_table(imp_df, "04_feature_importance_top20")

fig, ax = plt.subplots(figsize=(8, 6))
imp.head(15).sort_values().plot.barh(ax=ax, color="#4472C4")
ax.set_title("DT Original-53 – Top 15 impurity importances")
plt.tight_layout()
save_fig(fig, "05_feature_importance")
plt.show()

# %% [Notebook cell 21]
n_perm = min(PERM_ROWS, len(y_val_log))
perm_idx = rng.choice(len(y_val_log), n_perm, replace=False)

r = permutation_importance(
    dt_orig, X_val_num[perm_idx], y_val_log[perm_idx],
    n_repeats=PERM_REPEATS, random_state=RANDOM_STATE, n_jobs=-1,
    scoring="neg_root_mean_squared_error"
)
perm = pd.Series(r.importances_mean, index=feature_names).sort_values(ascending=False)
perm_df = perm.head(15).reset_index()
perm_df.columns = ["Feature", "Permutation importance (mean decrease in score)"]
display(perm_df)
save_table(perm_df, "05_permutation_importance")

# %% [Notebook cell 23]
# already have the 95% PCA model; also try a few fixed component counts
pca_rows = []
for n in [10, 20, n_comp, 40]:
    if n > X_train_num.shape[1]:
        continue
    p = PCA(n_components=n, random_state=RANDOM_STATE).fit(X_train_num)
    Xt, Xv = p.transform(X_train_num), p.transform(X_val_num)
    m = DecisionTreeRegressor(**best_params, random_state=RANDOM_STATE)
    m.fit(Xt, y_train_log)
    pred = m.predict(Xv)
    met = metrics_log_dollar(y_val_log, pred)
    met["n_components"] = n
    met["var_explained"] = p.explained_variance_ratio_.sum()
    pca_rows.append(met)

pca_cmp = pd.DataFrame(pca_rows)[["n_components", "var_explained", "Log RMSE", "Log R2", "Dollar MAE", "MdAPE"]]
print("PCA component sweep (validation)")
show(pca_cmp)
save_table(pca_cmp, "06_pca_component_sweep")

# %% [Notebook cell 25]
def inference_time(model, X, n_rep=5):
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        _ = model.predict(X)
        times.append(time.perf_counter() - t0)
    return np.mean(times)

eff = pd.DataFrame([
    {
        "Model": "DT Original-53",
        "Fit time (s)": fit_time_orig,
        "Inference time val (s)": inference_time(dt_orig, X_val_num),
        "Nodes": dt_orig.tree_.node_count,
        "Max depth": dt_orig.get_depth()
    },
    {
        "Model": "DT PCA",
        "Fit time (s)": fit_time_pca,
        "Inference time val (s)": inference_time(dt_pca, X_val_pca),
        "Nodes": dt_pca.tree_.node_count,
        "Max depth": dt_pca.get_depth()
    }
])
display(eff)
save_table(eff, "07_efficiency")

# %% [Notebook cell 27]
# ----- test with model trained only on train -----
if best_name == "DT Original-53":
    pred_test = dt_orig.predict(X_test_num)
    model_for_refit = DecisionTreeRegressor(**best_params, random_state=RANDOM_STATE)
    X_trval = np.vstack([X_train_num, X_val_num])
    X_test_final = X_test_num
else:
    pred_test = dt_pca.predict(X_test_pca)
    model_for_refit = DecisionTreeRegressor(**best_params, random_state=RANDOM_STATE)
    X_trval = np.vstack([X_train_pca, X_val_pca])
    X_test_final = X_test_pca

m_test_train_only = metrics_log_dollar(y_test_log, pred_test)
m_test_train_only["Setting"] = "Train only → Test"

# ----- refit on train+val -----
y_trval_log = np.concatenate([y_train_log, y_val_log])
t0 = time.perf_counter()
model_for_refit.fit(X_trval, y_trval_log)
refit_time = time.perf_counter() - t0
pred_test_refit = model_for_refit.predict(X_test_final)
m_test_refit = metrics_log_dollar(y_test_log, pred_test_refit)
m_test_refit["Setting"] = "Train+Val → Test"

test_results = pd.DataFrame([m_test_train_only, m_test_refit])
cols = ["Setting", "Log RMSE", "Log MAE", "Log R2", "Dollar MAE", "Dollar RMSE", "Dollar R2", "MdAPE", "Within 10%", "Within 20%"]
test_results = test_results[cols]
print("=== Test-set results ===")
show(test_results)
save_table(test_results, "08_test_results")

# save the final model
joblib.dump(model_for_refit, RESULTS_DIR / "models" / "dt_best_trainval.joblib", compress=3)
print(f"Refit time: {refit_time:.1f}s | Nodes: {model_for_refit.tree_.node_count}")

# %% [Notebook cell 29]
y_d = np.expm1(y_test_log)
p_d = np.maximum(0, np.expm1(pred_test_refit))
idx = rng.choice(len(y_d), min(5000, len(y_d)), replace=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_d[idx], p_d[idx], alpha=0.25, s=8, color="#4472C4")
lim = [0, np.percentile(y_d, 99)]
axes[0].plot(lim, lim, "r--", lw=1)
axes[0].set(xlim=lim, ylim=lim, xlabel="Actual ($)", ylabel="Predicted ($)",
            title="Test – Predicted vs Actual (train+val refit)")
axes[0].grid(True, alpha=0.3)

resid = p_d - y_d
axes[1].hist(resid, bins=80, color="#70AD47", edgecolor="none")
axes[1].axvline(0, color="red", ls="--")
axes[1].set(title="Test residuals ($)", xlabel="Residual")
axes[1].set_xlim(np.percentile(resid, 1), np.percentile(resid, 99))
plt.tight_layout()
save_fig(fig, "06_test_pred_and_residuals")
plt.show()

# %% [Notebook cell 31]
# save predictions
pred_df = pd.DataFrame({
    "actual_price": y_test,
    "pred_train_only": np.maximum(0, np.expm1(pred_test)),
    "pred_trainval_refit": np.maximum(0, np.expm1(pred_test_refit))
})
pred_df.to_csv(RESULTS_DIR / "predictions" / "test_predictions.csv", index=False)

# run config
config = {
    "n_numeric_features": N_NUMERIC,
    "feature_names": feature_names.tolist(),
    "price_floor": PRICE_FLOOR,
    "random_state": RANDOM_STATE,
    "quick_mode": QUICK_MODE,
    "best_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in best_params.items()},
    "selected_model": best_name,
    "pca_components": int(n_comp),
    "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    "total_runtime_minutes": round((time.perf_counter() - T0) / 60, 1)
}
(RESULTS_DIR / "run_config.json").write_text(json.dumps(config, indent=2))

# short markdown summary
lines = [
    "# Decision Tree – Results Summary",
    f"- Selected model: **{best_name}**",
    f"- Best hyper-parameters: `{best_params}`",
    f"- PCA components (≥95 % var): {n_comp}",
    "",
    "## Validation comparison",
    val_compare.to_string(index=False),
    "",
    "## Test results",
    test_results.to_string(index=False),
    "",
    "## Notes",
    "- All metrics for log models are shown both in log space and after expm1.",
    "- Final numbers come from the train+val refit (Section 11).",
    "- One-hot categoricals were intentionally excluded so that results are comparable with the boosting notebook that also uses only the 53 numeric features."
]
(RESULTS_DIR / "SUMMARY.md").write_text("\n".join(lines))
print((RESULTS_DIR / "SUMMARY.md").read_text())

# zip
zip_path = shutil.make_archive(str(RESULTS_DIR.parent / "dt_results"), "zip", RESULTS_DIR)
log(f"Saved results → {zip_path}")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("Not in Colab – download", zip_path, "manually.")

# %% [Notebook cell 33]

# Supplemental diagnostics. These do not overwrite the original models or scores.
from scipy.sparse import load_npz as _load_npz
from sklearn.model_selection import KFold as _KFold
import joblib as _joblib
import numpy as _np
import pandas as _pd

_names = _np.load(DATA_DIR / "feature_names.npy", allow_pickle=True).astype(str)
_keep = {"train": y_train_all >= PRICE_FLOOR,
         "val": y_val_all >= PRICE_FLOOR,
         "test": y_test_all >= PRICE_FLOOR}
_Xfull = {
    "train": _load_npz(DATA_DIR / "X_train.npz")[_keep["train"]].tocsr(),
    "val": _load_npz(DATA_DIR / "X_val.npz")[_keep["val"]].tocsr(),
    "test": _load_npz(DATA_DIR / "X_test.npz")[_keep["test"]].tocsr(),
}

def _decode(X, prefix):
    cols = _np.flatnonzero(_np.char.startswith(_names, prefix))
    if not len(cols):
        raise ValueError("Missing one-hot fields for " + prefix)
    block = X[:, cols].tocsr()
    active = _np.asarray(block.getnnz(axis=1)).ravel() > 0
    choice = _np.asarray(block.argmax(axis=1)).ravel()
    out = _np.full(X.shape[0], "__MISSING__", dtype=object)
    out[active] = [str(_names[cols[j]])[len(prefix):] for j in choice[active]]
    return out

_neighborhood = {s: _decode(_Xfull[s], "neighborhood_") for s in ("train", "val", "test")}
_bclass = {s: _decode(_Xfull[s], "building_class_as_of_final_") for s in ("train", "val", "test")}
_first_class = _np.array([str(x)[:1] for x in _bclass["test"]], dtype=object)
_type_test = _np.where(_np.isin(_first_class, ["A", "B"]), "A/B residential",
            _np.where(_np.isin(_first_class, ["C", "D", "R"]), "C/D/R condo-coop", "Other or missing"))

def _metric_row(y, pred_log):
    y = _np.asarray(y, dtype=float)
    p = _np.maximum(0.0, _np.expm1(_np.asarray(pred_log, dtype=float)))
    ape = _np.abs(y-p) / _np.maximum(y, 1.0)
    return {"Rows": len(y), "Dollar MAE": _np.mean(_np.abs(y-p)),
            "Dollar RMSE": _np.sqrt(_np.mean((y-p)**2)),
            "Dollar R2": 1-_np.sum((y-p)**2)/_np.sum((y-y.mean())**2),
            "MdAPE": _np.median(ape), "Within 20%": _np.mean(ape <= .20)}

# Test-set performance by residential class A/B vs condo/co-op classes C/D/R.
# The cell uses each notebook's held-out predictions without retraining.
_prediction_map = {"Decision Tree (train+validation refit)": pred_test_refit}
_type_rows = []
for _model, _pred in _prediction_map.items():
    for _group in ("A/B residential", "C/D/R condo-coop", "Other or missing"):
        _m = _type_test == _group
        if _m.any():
            _type_rows.append({"Model": _model, "Property class group": _group,
                               **_metric_row(y_test[_m], _pred[_m])})
_property_type_results = _pd.DataFrame(_type_rows)
display(_property_type_results)
save_table(_property_type_results, "22_property_type_test_metrics")

# Leak-safe neighborhood x building-class median historical price/sq-ft.
# Training values are five-fold out-of-fold; validation uses only train history;
# test uses train+validation history. Unseen groups use the relevant global median.
_scaler = _joblib.load(DATA_DIR / "scaler.pkl")
_gsf = _names[:N_NUMERIC].tolist().index("gross_square_feet")
_area = {}
for _s, _X in [("train", X_train_num), ("val", X_val_num), ("test", X_test_num)]:
    _area[_s] = _np.asarray(_X[:, _gsf], dtype=float) * float(_scaler.scale_[_gsf]) + float(_scaler.mean_[_gsf])
_price = {"train": _np.asarray(y_train, dtype=float),
          "val": _np.asarray(y_val, dtype=float), "test": _np.asarray(y_test, dtype=float)}
_ppsf = {s: _np.divide(_price[s], _area[s], out=_np.full(len(_price[s]), _np.nan),
                       where=_np.isfinite(_area[s]) & (_area[s] > 0)) for s in _price}
_keys = {s: list(zip(_neighborhood[s].astype(str), _bclass[s].astype(str))) for s in _price}

def _mapping(keys, vals):
    good = _np.isfinite(vals) & _np.asarray([("__MISSING__" not in k) for k in keys])
    fallback = float(_np.nanmedian(vals[good])) if good.any() else float(_np.nanmedian(vals))
    frame = _pd.DataFrame({"value": vals[good]})
    frame["key"] = _pd.Series([keys[i] for i in _np.flatnonzero(good)], dtype=object)
    return frame.groupby("key", sort=False)["value"].median().to_dict(), fallback

def _apply(keys, mapping, fallback):
    known = _np.asarray([k in mapping for k in keys])
    return _np.asarray([mapping.get(k, fallback) for k in keys], dtype=float), known

_context_train = _np.full(len(y_train), _np.nan)
for _fit, _hold in _KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(y_train):
    _map, _fallback = _mapping([_keys["train"][i] for i in _fit], _ppsf["train"][_fit])
    _context_train[_hold], _ = _apply([_keys["train"][i] for i in _hold], _map, _fallback)
_train_map, _train_fallback = _mapping(_keys["train"], _ppsf["train"])
_context_val, _val_known = _apply(_keys["val"], _train_map, _train_fallback)
_history_keys = _keys["train"] + _keys["val"]
_history_ppsf = _np.concatenate([_ppsf["train"], _ppsf["val"]])
_test_map, _test_fallback = _mapping(_history_keys, _history_ppsf)
_context_test, _test_known = _apply(_keys["test"], _test_map, _test_fallback)

# Candidate augmented matrices for a separate model refit; baseline inputs stay intact.
X_train_ppsf_context = _np.column_stack([X_train_num, _context_train])
X_val_ppsf_context = _np.column_stack([X_val_num, _context_val])
X_test_ppsf_context = _np.column_stack([X_test_num, _context_test])
_context_report = _pd.DataFrame([
    {"Split":"Train (5-fold OOF)", "Rows":len(y_train), "Known group share":_np.isfinite(_context_train).mean(),
     "Median context ($/sq ft)":_np.nanmedian(_context_train)},
    {"Split":"Validation (train history)", "Rows":len(y_val), "Known group share":_val_known.mean(),
     "Median context ($/sq ft)":_np.nanmedian(_context_val)},
    {"Split":"Test (train+validation history)", "Rows":len(y_test), "Known group share":_test_known.mean(),
     "Median context ($/sq ft)":_np.nanmedian(_context_test)},
])
display(_context_report)
save_table(_context_report, "23_leakage_safe_price_sqft_context")

# Recover square feet from the saved training scaler and audit true zeros.
_zero = {s: _np.isfinite(_area[s]) & _np.isclose(_area[s], 0.0, atol=1e-2) for s in _area}
_zero_report = _pd.DataFrame([{"Split":s.title(), "Zero gross_square_feet":int(mask.sum())}
                              for s, mask in _zero.items()])
display(_zero_report)
save_table(_zero_report, "24_zero_gross_square_feet_audit")

# Candidate feature copies for a later refit. XGBoost can route NaNs natively;
# estimators requiring finite inputs should use a training-fold median instead.
X_train_gsf_missing = X_train_num.copy()
X_val_gsf_missing = X_val_num.copy()
X_test_gsf_missing = X_test_num.copy()
for _s, _X in [("train", X_train_gsf_missing), ("val", X_val_gsf_missing), ("test", X_test_gsf_missing)]:
    _X[_zero[_s], _gsf] = _np.nan
print("Diagnostic candidates created; original model inputs and scores are unchanged.")

