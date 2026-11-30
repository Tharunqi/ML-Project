# %% [Notebook cell 3]
%pip install -q xgboost
import time, json, pickle, shutil, zipfile, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from IPython.display import display
from scipy.sparse import load_npz
from scipy.stats import spearmanr
import sklearn, xgboost
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
plt.style.use("seaborn-v0_8-whitegrid")

# ---- run settings -------------------------------------------------------
QUICK_MODE = False          # True = tiny settings, only to check that the notebook runs end to end
N_NUMERIC = 53
PRICE_FLOOR = 1_000
if QUICK_MODE:
    TUNING_SAMPLE_MAX, ITER_XGB, ITER_SLOW, CV_SPLITS = 5_000, 4, 3, 2
    STUDY_ROWS_MAX, PERM_ROWS, PERM_REPEATS, XGB_S2_DEPTHS = 5_000, 500, 2, [6]
    LC_SIZES, STAGED_ROWS, XGB_S2_ROUNDS = [2_000, 5_000], 1_000, 300
else:
    TUNING_SAMPLE_MAX, ITER_XGB, ITER_SLOW, CV_SPLITS = 15_000, 24, 12, 3
    STUDY_ROWS_MAX, PERM_ROWS, PERM_REPEATS, XGB_S2_DEPTHS = 20_000, 3_000, 3, [6, 8, 10]
    LC_SIZES, STAGED_ROWS, XGB_S2_ROUNDS = [5_000, 20_000, 50_000, 100_000], 5_000, 4_000

# ---- results folder -----------------------------------------------------
RESULTS_DIR = Path("/content/boosting_results")
for sub in ("figures", "tables", "models", "predictions"):
    (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)

T0 = time.perf_counter()
def log(msg): print(f"[{(time.perf_counter()-T0)/60:5.1f} min] {msg}", flush=True)
def save_table(df, name, index=False): df.to_csv(RESULTS_DIR/"tables"/f"{name}.csv", index=index)
def save_fig(fig, name): fig.savefig(RESULTS_DIR/"figures"/f"{name}.png", dpi=150, bbox_inches="tight")

FMT = {"Log MAE": "{:.4f}", "Log RMSE": "{:.4f}", "Log R2": "{:.4f}", "Dollar MAE": "${:,.0f}",
       "Dollar RMSE": "${:,.0f}", "Dollar R2": "{:.4f}", "MdAPE": "{:.1%}", "Within 10%": "{:.1%}",
       "Within 20%": "{:.1%}", "Change in log-RMSE": "{:+.4f}"}
def show(df): display(df.style.format({k: v for k, v in FMT.items() if k in df.columns}))

print("sklearn", sklearn.__version__, "| xgboost", xgboost.__version__, "| QUICK_MODE =", QUICK_MODE)

# %% [Notebook cell 5]
ZIP_PATH = Path("/content/real_estate_model_data.zip")
DATA_DIR = Path("/content/real_estate_model_data")

if not ZIP_PATH.exists():
    try:
        from google.colab import files
        print("Please upload real_estate_model_data.zip ...")
        uploaded = files.upload()
        ZIP_PATH = Path("/content") / list(uploaded.keys())[0]
    except ImportError:
        raise FileNotFoundError(f"Could not find {ZIP_PATH}. Update ZIP_PATH to the archive location.")

DATA_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as archive:
    archive.extractall(DATA_DIR)
DATA_DIR = next(DATA_DIR.rglob("X_train.npz")).parent      # works if the zip has a sub-folder

X_train = load_npz(DATA_DIR/"X_train.npz")[:, :N_NUMERIC].tocsr()
X_val   = load_npz(DATA_DIR/"X_val.npz")[:, :N_NUMERIC].tocsr()
X_test  = load_npz(DATA_DIR/"X_test.npz")[:, :N_NUMERIC].tocsr()
y_train_all = np.load(DATA_DIR/"y_train.npy"); y_val_all = np.load(DATA_DIR/"y_val.npy"); y_test_all = np.load(DATA_DIR/"y_test.npy")
feature_names = np.asarray(np.load(DATA_DIR/"feature_names.npy", allow_pickle=True)).astype(str)[:N_NUMERIC]
assert len(feature_names) == N_NUMERIC
print("Train", X_train.shape, "| Val", X_val.shape, "| Test", X_test.shape)
print("Features:", ", ".join(feature_names))

# %% [Notebook cell 7]
train_mask, val_mask, test_mask = (y_train_all >= PRICE_FLOOR), (y_val_all >= PRICE_FLOOR), (y_test_all >= PRICE_FLOOR)
X_train, y_train = X_train[train_mask], y_train_all[train_mask].astype(float)
X_val,   y_val   = X_val[val_mask],     y_val_all[val_mask].astype(float)
X_test,  y_test  = X_test[test_mask],   y_test_all[test_mask].astype(float)
for X, y in ((X_train, y_train), (X_val, y_val), (X_test, y_test)):
    assert X.shape[0] == len(y) and np.isfinite(y).all() and (y >= PRICE_FLOOR).all()

split_summary = pd.DataFrame({
    "Split": ["Train (2016-2022)", "Validation (2023)", "Test (2024-2025)"],
    "Rows before filter": [len(y_train_all), len(y_val_all), len(y_test_all)],
    "Removed (< $1,000)": [(~train_mask).sum(), (~val_mask).sum(), (~test_mask).sum()],
    "Rows used": [len(y_train), len(y_val), len(y_test)],
    "Median price ($)": [np.median(y_train), np.median(y_val), np.median(y_test)],
})
save_table(split_summary, "00_split_summary")
display(split_summary)

# %% [Notebook cell 9]
y_train_log, y_val_log, y_test_log = np.log1p(y_train), np.log1p(y_val), np.log1p(y_test)
X_train_num = X_train.toarray().astype(np.float32)
X_val_num   = X_val.toarray().astype(np.float32)
X_test_num  = X_test.toarray().astype(np.float32)

train_medians = np.nanmedian(np.where(np.isfinite(X_train_num), X_train_num, np.nan), axis=0)
train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)
def clean_numeric(X): return np.where(np.isfinite(X), X, train_medians).astype(np.float32)
X_train_num, X_val_num, X_test_num = map(clean_numeric, (X_train_num, X_val_num, X_test_num))
name_to_idx = {n: i for i, n in enumerate(feature_names)}

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(y_train, bins=60, color="#4472C4"); axes[0].set(title="Sale price ($)", xlabel="Sale price", ylabel="Count")
axes[1].hist(y_train_log, bins=60, color="#70AD47"); axes[1].set(title="log1p(sale price)", xlabel="log1p(price)")
plt.tight_layout(); save_fig(fig, "01_target_distribution"); plt.show()

# %% [Notebook cell 11]
pca95 = PCA(n_components=0.95, svd_solver="full").fit(X_train_num)
X_train_pca, X_val_pca, X_test_pca = (pca95.transform(X) for X in (X_train_num, X_val_num, X_test_num))
print(f"Numeric dimensions: {N_NUMERIC} -> {pca95.n_components_} | variance retained {pca95.explained_variance_ratio_.sum():.3%}")
fig = plt.figure(figsize=(8, 4))
plt.plot(np.cumsum(pca95.explained_variance_ratio_), marker="o", markersize=3)
plt.axhline(0.95, color="red", linestyle="--", label="95% threshold")
plt.xlabel("Number of components"); plt.ylabel("Cumulative explained variance"); plt.title("PCA on numeric features (train only)"); plt.legend()
plt.tight_layout(); save_fig(fig, "02_pca_explained_variance"); plt.show()

# %% [Notebook cell 13]
rng = np.random.default_rng(RANDOM_STATE)
tune_rows = rng.choice(len(y_train_log), size=min(TUNING_SAMPLE_MAX, len(y_train_log)), replace=False)
X_tune, y_tune = X_train_num[tune_rows], y_train_log[tune_rows]
cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

def run_search(name, base, space, n_iter):
    t = time.perf_counter()
    s = RandomizedSearchCV(base, space, n_iter=n_iter, scoring="neg_root_mean_squared_error", cv=cv,
                           random_state=RANDOM_STATE, n_jobs=1, refit=False, return_train_score=True)
    s.fit(X_tune, y_tune)
    log(f"{name}: search finished in {time.perf_counter()-t:.0f}s | best CV log-RMSE = {-s.best_score_:.4f}")
    print("Best parameters:", s.best_params_)
    res = pd.DataFrame(s.cv_results_).sort_values("rank_test_score")
    res["params"] = res["params"].astype(str)
    save_table(res, "cv_results_" + name.lower().replace(" ", "_"))
    return s
print(f"Tuning rows: {len(tune_rows):,} of {len(y_train_log):,} | {CV_SPLITS}-fold CV | XGB {ITER_XGB} / Ada & GBR {ITER_SLOW} candidates")

# %% [Notebook cell 15]
xgb_base = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
                        random_state=RANDOM_STATE, n_jobs=-1)
xgb_space = {"n_estimators": [150, 300, 500], "learning_rate": [0.03, 0.06, 0.1], "max_depth": [4, 6, 8],
             "min_child_weight": [1, 5, 10], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [1.0, 5.0, 10.0]}
xgb_search = run_search("XGBoost", xgb_base, xgb_space, ITER_XGB)

# %% [Notebook cell 17]
ada_tree_arg = "estimator" if "estimator" in AdaBoostRegressor().get_params() else "base_estimator"
ada_base = AdaBoostRegressor(random_state=RANDOM_STATE, **{ada_tree_arg: DecisionTreeRegressor(random_state=RANDOM_STATE)})
ada_space = {"n_estimators": [50, 100, 150], "learning_rate": [0.03, 0.1, 0.3, 1.0],
             f"{ada_tree_arg}__max_depth": [3, 4, 6, 8], f"{ada_tree_arg}__min_samples_leaf": [1, 5, 10, 20],
             "loss": ["linear", "square", "exponential"]}
ada_search = run_search("AdaBoost", ada_base, ada_space, ITER_SLOW)

# %% [Notebook cell 19]
gbr_base = GradientBoostingRegressor(loss="squared_error", random_state=RANDOM_STATE)
gbr_space = {"n_estimators": [120, 180, 240], "learning_rate": [0.06, 0.1, 0.15], "max_depth": [3, 4],
             "min_samples_leaf": [5, 10, 20], "subsample": [0.7, 0.85], "max_features": [0.5, 0.8, None]}
gbr_search = run_search("Gradient Boosting", gbr_base, gbr_space, ITER_SLOW)

# %% [Notebook cell 21]
# ---------- XGBoost stage 2: full train, early stopping on validation ----------
xgb_best = dict(xgb_search.best_params_)
shared = {k: v for k, v in xgb_best.items() if k not in ("n_estimators", "learning_rate", "max_depth")}
S2_LR = 0.05
s2_rows, best_s2 = [], None
for depth in sorted(set(XGB_S2_DEPTHS) | ({xgb_best["max_depth"]} if not QUICK_MODE else set())):
    t = time.perf_counter()
    m = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", tree_method="hist", random_state=RANDOM_STATE,
                     n_jobs=-1, n_estimators=XGB_S2_ROUNDS, learning_rate=S2_LR, max_depth=depth,
                     early_stopping_rounds=100, **shared)
    m.fit(X_train_num, y_train_log, eval_set=[(X_val_num, y_val_log)], verbose=False)
    row = {"max_depth": depth, "best_round": m.best_iteration + 1, "val log-RMSE": m.best_score, "seconds": time.perf_counter()-t}
    s2_rows.append(row); log(f"XGBoost stage 2, depth {depth}: {row['best_round']} rounds, val log-RMSE {row['val log-RMSE']:.4f}")
    if best_s2 is None or row["val log-RMSE"] < best_s2["val log-RMSE"]: best_s2 = row
xgb_stage2_table = pd.DataFrame(s2_rows); save_table(xgb_stage2_table, "03_xgboost_stage2_depth_search"); display(xgb_stage2_table)

XGB_FINAL_PARAMS = dict(objective="reg:squarederror", eval_metric="rmse", tree_method="hist", random_state=RANDOM_STATE,
                        n_jobs=-1, learning_rate=S2_LR, max_depth=best_s2["max_depth"], **shared)
XGB_ROUNDS = best_s2["best_round"]

models, fit_times = {}, {}
t = time.perf_counter()
models["XGBoost"] = XGBRegressor(n_estimators=XGB_ROUNDS, **XGB_FINAL_PARAMS).fit(X_train_num, y_train_log)
fit_times["XGBoost"] = time.perf_counter() - t
log(f"XGBoost final fit (train only, {XGB_ROUNDS} rounds): {fit_times['XGBoost']:.1f}s")

# ---------- AdaBoost and Gradient Boosting on the full training set ----------
for name, base, search in (("AdaBoost", ada_base, ada_search), ("Gradient Boosting", gbr_base, gbr_search)):
    t = time.perf_counter()
    models[name] = clone(base).set_params(**search.best_params_).fit(X_train_num, y_train_log)
    fit_times[name] = time.perf_counter() - t
    log(f"{name} final fit: {fit_times[name]:.1f}s")

# Unfitted copies used for the (faster) feature studies on a fixed training subsample.
study_estimators = {
    "XGBoost": clone(xgb_base).set_params(**xgb_search.best_params_),
    "AdaBoost": clone(models["AdaBoost"]),
    "Gradient Boosting": clone(models["Gradient Boosting"]),
}
final_params = {"XGBoost (stage 2)": {**XGB_FINAL_PARAMS, "n_estimators": XGB_ROUNDS},
                "XGBoost (stage-1 search)": xgb_search.best_params_,
                "AdaBoost": ada_search.best_params_, "Gradient Boosting": gbr_search.best_params_}

# %% [Notebook cell 23]
# ---- Equal-effort step: let AdaBoost and Gradient Boosting also choose their number of rounds ----
# AdaBoost: pick the best stage of the 50-round model on a validation sample, then refit with that many rounds.
sub = np.random.default_rng(RANDOM_STATE).choice(len(y_val_log), size=min(10_000, len(y_val_log)), replace=False)
ada_errs = [mean_squared_error(y_val_log[sub], p) ** 0.5 for p in models["AdaBoost"].staged_predict(X_val_num[sub])]
ada_rounds = int(np.argmin(ada_errs)) + 1
log(f"AdaBoost: best stage = {ada_rounds} of {len(ada_errs)} rounds (val log-RMSE {min(ada_errs):.4f} vs {ada_errs[-1]:.4f} at the last round)")
t = time.perf_counter()
models["AdaBoost"] = clone(ada_base).set_params(**{**ada_search.best_params_, "n_estimators": ada_rounds}).fit(X_train_num, y_train_log)
fit_times["AdaBoost"] = time.perf_counter() - t

# Gradient Boosting: allow many more trees, stop automatically using an internal 10% hold-out of the TRAINING data
# (leak-free: validation and test are not used for stopping).
GBR_MAX_TREES = 600
t = time.perf_counter()
gbr_params = {**gbr_search.best_params_, "n_estimators": GBR_MAX_TREES}
models["Gradient Boosting"] = clone(gbr_base).set_params(**gbr_params, n_iter_no_change=20, validation_fraction=0.1, tol=1e-4
                                                         ).fit(X_train_num, y_train_log)
fit_times["Gradient Boosting"] = time.perf_counter() - t
log(f"Gradient Boosting: stopped at {models['Gradient Boosting'].n_estimators_} trees (cap {GBR_MAX_TREES}), fit {fit_times['Gradient Boosting']:.0f}s")

# keep the feature-study estimators and saved settings consistent with the new models
study_estimators["AdaBoost"] = clone(models["AdaBoost"])
study_estimators["Gradient Boosting"] = clone(models["Gradient Boosting"])
final_params["AdaBoost"] = {**ada_search.best_params_, "n_estimators": ada_rounds}
final_params["Gradient Boosting"] = {**gbr_params, "n_estimators_used": int(models["Gradient Boosting"].n_estimators_)}
# Freeze the number of trees actually used, so any later clone() of this model refits exactly that many trees.
models["Gradient Boosting"].set_params(n_estimators=int(models["Gradient Boosting"].n_estimators_), n_iter_no_change=None)
study_estimators["Gradient Boosting"] = clone(models["Gradient Boosting"])

# %% [Notebook cell 24]
def regression_metrics(y_true_log, pred_log, y_true_dollars):
    pred_d = np.maximum(0.0, np.expm1(pred_log))
    ape = np.abs(pred_d - y_true_dollars) / y_true_dollars
    return {"Log MAE": mean_absolute_error(y_true_log, pred_log),
            "Log RMSE": mean_squared_error(y_true_log, pred_log) ** 0.5,
            "Log R2": r2_score(y_true_log, pred_log),
            "Dollar MAE": mean_absolute_error(y_true_dollars, pred_d),
            "Dollar RMSE": mean_squared_error(y_true_dollars, pred_d) ** 0.5,
            "Dollar R2": r2_score(y_true_dollars, pred_d),
            "MdAPE": float(np.median(ape)), "Within 10%": float(np.mean(ape <= 0.10)), "Within 20%": float(np.mean(ape <= 0.20))}

validation_predictions_log = {n: m.predict(X_val_num) for n, m in models.items()}
validation_results = pd.DataFrame([{"Model": n, **regression_metrics(y_val_log, p, y_val)}
                                   for n, p in validation_predictions_log.items()]).sort_values("Log RMSE")
save_table(validation_results, "04_validation_results"); show(validation_results)

# Effect of the stage-2 refinement (search-only XGBoost was tuned on the small subsample)
stage1_xgb = clone(xgb_base).set_params(**xgb_search.best_params_).fit(X_tune, y_tune)
refine = pd.DataFrame([
    {"XGBoost version": "Stage 1: searched params, tuning subsample", **regression_metrics(y_val_log, stage1_xgb.predict(X_val_num), y_val)},
    {"XGBoost version": "Stage 2: full train + early stopping (final)", **regression_metrics(y_val_log, validation_predictions_log["XGBoost"], y_val)}])
save_table(refine, "05_xgboost_refinement"); show(refine)

# %% [Notebook cell 26]
def quintile_labels(y): return pd.qcut(y, q=5, labels=False, duplicates="drop") + 1
def error_by_group(y_d, pred_log, groups):
    p = np.maximum(0.0, np.expm1(pred_log)); ae = np.abs(y_d - p)
    return pd.DataFrame({"g": groups, "ae": ae, "ape": ae / y_d}).groupby("g").agg(MAE=("ae", "mean"), MdAPE=("ape", "median"), n=("ae", "size"))

q_val = quintile_labels(y_val)
borough_col = X_val_num[:, name_to_idx["borough_sales"]]
use_borough = len(np.unique(borough_col)) <= 10

fig, axes = plt.subplots(2, 3, figsize=(19, 10))
for name, pred in validation_predictions_log.items():
    axes[0, 0].scatter(y_val_log, pred, s=6, alpha=0.2, label=name)
    axes[0, 1].hist(y_val_log - pred, bins=50, alpha=0.4, density=True, label=name)
    g = error_by_group(y_val, pred, q_val); axes[0, 2].plot(g.index, g["MAE"], marker="o", label=name)
    dec = pd.qcut(pred, 10, labels=False, duplicates="drop")
    bias = pd.Series(y_val_log - pred).groupby(dec).mean(); axes[1, 0].plot(bias.index + 1, bias.values, marker="o", label=name)
    axes[1, 1].plot(g.index, g["MdAPE"] * 100, marker="o", label=name)
    if use_borough:
        gb = error_by_group(y_val, pred, borough_col); axes[1, 2].plot(gb.index.astype(int).astype(str), gb["MdAPE"] * 100, marker="o", label=name)
lo, hi = y_val_log.min(), y_val_log.max()
axes[0, 0].plot([lo, hi], [lo, hi], "k--", lw=1); axes[0, 0].set(title="Actual vs predicted (log)", xlabel="Actual", ylabel="Predicted")
axes[0, 1].axvline(0, color="k", ls="--", lw=1); axes[0, 1].set(title="Residual distribution (log)", xlabel="Actual - predicted")
axes[0, 2].set(title="Dollar MAE by actual-price quintile", xlabel="Quintile (low to high)", ylabel="MAE ($)")
axes[1, 0].axhline(0, color="k", ls="--", lw=1); axes[1, 0].set(title="Mean residual by predicted-price decile (bias)", xlabel="Predicted decile", ylabel="Mean residual (log)")
axes[1, 1].set(title="Median % error by price quintile", xlabel="Quintile (low to high)", ylabel="MdAPE (%)")
axes[1, 2].set(title="Median % error by borough code" if use_borough else "Borough panel skipped", xlabel="borough_sales code", ylabel="MdAPE (%)")
for ax in axes.ravel(): ax.legend(fontsize=8)
plt.tight_layout(); save_fig(fig, "06_validation_prediction_diagnostics"); plt.show()

err_quint = pd.concat({n: error_by_group(y_val, p, q_val) for n, p in validation_predictions_log.items()}, names=["Model", "Quintile"]).reset_index()
save_table(err_quint, "07_validation_error_by_price_quintile"); display(err_quint.style.format({"MAE": "${:,.0f}", "MdAPE": "{:.1%}"}))

# %% [Notebook cell 28]
importance_tables = {}
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, (name, model) in zip(axes, models.items()):
    t = pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
    t["Cumulative importance"] = t["Importance"].cumsum() / t["Importance"].sum()
    importance_tables[name] = t
    top = t.head(12).sort_values("Importance"); ax.barh(top["Feature"], top["Importance"], color="#4472C4"); ax.set_title(name)
fig.suptitle("Top numeric features by fitted-model importance"); plt.tight_layout(); save_fig(fig, "08_feature_importance"); plt.show()
all_imp = pd.concat({n: t for n, t in importance_tables.items()}, names=["Model"]).reset_index(level=0)
save_table(all_imp, "08_feature_importance_all_models")
for n, t in importance_tables.items():
    k80 = int((t["Cumulative importance"] < 0.80).sum() + 1)
    print(f"{n}: top {k80} features account for 80% of importance")
display(pd.concat({n: t.head(10).reset_index(drop=True)[["Feature", "Importance"]] for n, t in importance_tables.items()}, axis=1))

# %% [Notebook cell 30]
perm_rng = np.random.default_rng(RANDOM_STATE)
perm_rows = perm_rng.choice(len(y_val_log), size=min(PERM_ROWS, len(y_val_log)), replace=False)
permutation_tables = {}
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, (name, model) in zip(axes, models.items()):
    t0 = time.perf_counter()
    r = permutation_importance(model, X_val_num[perm_rows], y_val_log[perm_rows], scoring="neg_root_mean_squared_error",
                               n_repeats=PERM_REPEATS, random_state=RANDOM_STATE, n_jobs=1)
    t = pd.DataFrame({"Feature": feature_names, "Increase in log-RMSE": r.importances_mean, "Repeat SD": r.importances_std}
                     ).sort_values("Increase in log-RMSE", ascending=False)
    permutation_tables[name] = t
    top = t.head(12).sort_values("Increase in log-RMSE")
    ax.barh(top["Feature"], top["Increase in log-RMSE"], xerr=top["Repeat SD"], color="#C55A11", alpha=0.85); ax.set_title(name)
    log(f"permutation importance done for {name} ({time.perf_counter()-t0:.0f}s)")
fig.suptitle("Permutation importance (validation sample)"); plt.tight_layout(); save_fig(fig, "09_permutation_importance"); plt.show()
save_table(pd.concat(permutation_tables, names=["Model"]).reset_index(level=0), "09_permutation_importance_all_models")

perm_matrix = pd.DataFrame({n: t.set_index("Feature")["Increase in log-RMSE"] for n, t in permutation_tables.items()}).loc[feature_names]
rank_corr = perm_matrix.corr(method="spearman")
fig, ax = plt.subplots(figsize=(5.5, 4.5)); im = ax.imshow(rank_corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(3)); ax.set_xticklabels(rank_corr.columns, rotation=20); ax.set_yticks(range(3)); ax.set_yticklabels(rank_corr.index)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{rank_corr.values[i, j]:.2f}", ha="center", va="center")
ax.set_title("Spearman rank agreement of permutation importance"); plt.colorbar(im); plt.tight_layout()
save_fig(fig, "10_importance_rank_agreement"); plt.show()

consensus = perm_matrix.rank(ascending=False).mean(axis=1).sort_values().rename("Mean permutation rank").to_frame()
consensus = consensus.join(perm_matrix); save_table(consensus.reset_index().rename(columns={"index": "Feature"}), "10_consensus_feature_ranking")
print("Features ranked best on average across the three models:"); display(consensus.head(10))

# %% [Notebook cell 32]
study_rng = np.random.default_rng(RANDOM_STATE)
study_rows = study_rng.choice(len(y_train_log), size=min(STUDY_ROWS_MAX, len(y_train_log)), replace=False)
pca11 = PCA(n_components=11, random_state=RANDOM_STATE).fit(X_train_num)
X_train_pca11, X_val_pca11 = pca11.transform(X_train_num).astype(np.float32), pca11.transform(X_val_num).astype(np.float32)
feature_configs = {"Numeric (53)": (X_train_num, X_val_num), "PCA-11": (X_train_pca11, X_val_pca11),
                   f"PCA-95% ({pca95.n_components_})": (X_train_pca.astype(np.float32), X_val_pca.astype(np.float32))}
feature_study_models, pca_rows = {n: {} for n in models}, []
for model_name, est in study_estimators.items():
    for cfg, (Xtr, Xva) in feature_configs.items():
        t0 = time.perf_counter()
        m = clone(est).fit(Xtr[study_rows], y_train_log[study_rows])
        feature_study_models[model_name][cfg] = m
        pca_rows.append({"Model": model_name, "Feature configuration": cfg, "Features": Xtr.shape[1],
                         **regression_metrics(y_val_log, m.predict(Xva), y_val)})
    log(f"PCA study done for {model_name}")
pca_results = pd.DataFrame(pca_rows); save_table(pca_results, "11_pca_comparison"); show(pca_results)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, mn in zip(axes, models):
    s = pca_results[pca_results["Model"] == mn]
    ax.bar(s["Feature configuration"], s["Log RMSE"], color=["#4472C4", "#70AD47", "#ED7D31"]); ax.set_title(mn)
    ax.set_ylabel("Validation log-RMSE"); ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(s["Log RMSE"].min() * 0.95, s["Log RMSE"].max() * 1.03)
plt.suptitle("Numeric vs PCA representations"); plt.tight_layout(); save_fig(fig, "11_pca_comparison"); plt.show()

# %% [Notebook cell 34]
def numeric_feature_group(f):
    n = str(f).lower()
    if any(t in n for t in ("borough", "zip", "community_board", "council_district", "schooldist", "policeprct", "healtharea",
                            "sanitdistrict", "healthcenterdistrict", "property_lat", "property_lon", "neighborhood", "nta")):
        return "Geography and districts"
    if any(t in n for t in ("residential_units", "commercial_units", "total_units", "unitsres", "unitstotal", "square_feet", "lotarea",
                            "bldgarea", "comarea", "resarea", "officearea", "retailarea", "garagearea", "strgearea", "factryarea",
                            "otherarea", "numbldgs", "numfloors", "lotfront", "lotdepth", "bldgfront", "bldgdepth", "area_ratio", "easements")):
        return "Size and capacity"
    if any(t in n for t in ("year_built", "yearbuilt", "yearalter", "building_age", "sale_year", "construction_year")):
        return "Age and time"
    if any(t in n for t in ("zoning", "zone", "builtfar", "residfar", "commfar", "facilfar", "affresfar", "mnffar", "building_class",
                            "bldgclass", "tax_class", "landuse", "areasource", "proxcode", "lottype", "bsmtcode")):
        return "Zoning and property classification"
    return "Other numeric features"

labels = np.array([numeric_feature_group(n) for n in feature_names])
feature_groups = {g: np.flatnonzero(labels == g) for g in dict.fromkeys(labels)}
group_table = pd.DataFrame([{"Group": g, "Count": len(i), "Features": ", ".join(feature_names[i])} for g, i in feature_groups.items()])
assert sum(len(i) for i in feature_groups.values()) == N_NUMERIC
save_table(group_table, "12_feature_groups"); display(group_table)

ablation_rows = []
for mn, est in study_estimators.items():
    base_pred = feature_study_models[mn]["Numeric (53)"].predict(X_val_num)
    ablation_rows.append({"Model": mn, "Configuration": "All numeric features", "Removed group": "None", "Features remaining": N_NUMERIC,
                          **regression_metrics(y_val_log, base_pred, y_val)})
    for g, rem in feature_groups.items():
        keep = np.setdiff1d(np.arange(N_NUMERIC), rem)
        m = clone(est).fit(X_train_num[study_rows][:, keep], y_train_log[study_rows])
        ablation_rows.append({"Model": mn, "Configuration": f"Without {g}", "Removed group": g, "Features remaining": len(keep),
                              **regression_metrics(y_val_log, m.predict(X_val_num[:, keep]), y_val)})
    log(f"ablation done for {mn}")
ablation_results = pd.DataFrame(ablation_rows)
base_lookup = ablation_results[ablation_results["Removed group"] == "None"].set_index("Model")["Log RMSE"]
ablation_results["Change in log-RMSE"] = ablation_results["Log RMSE"] - ablation_results["Model"].map(base_lookup)
save_table(ablation_results, "12_group_ablation"); show(ablation_results.sort_values(["Model", "Change in log-RMSE"]))

plot_df = ablation_results[ablation_results["Removed group"] != "None"]
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
for ax, mn in zip(axes, models):
    s = plot_df[plot_df["Model"] == mn].sort_values("Change in log-RMSE")
    ax.barh(s["Removed group"], s["Change in log-RMSE"], color="#C55A11"); ax.axvline(0, color="k", lw=0.8); ax.set_title(mn)
    ax.set_xlabel("Change in validation log-RMSE")
fig.suptitle("Feature-group ablation (positive = group was useful)"); plt.tight_layout(); save_fig(fig, "12_group_ablation"); plt.show()

# %% [Notebook cell 36]
topk_rows = []
K_LIST = [5, 10, 20, 30]
for mn, est in study_estimators.items():
    ranked = importance_tables[mn]["Feature"].tolist()
    full_rmse = ablation_results[(ablation_results["Model"] == mn) & (ablation_results["Removed group"] == "None")]["Log RMSE"].iloc[0]
    for k in K_LIST:
        idx = [name_to_idx[f] for f in ranked[:k]]
        m = clone(est).fit(X_train_num[study_rows][:, idx], y_train_log[study_rows])
        topk_rows.append({"Model": mn, "Top-k features": k, **regression_metrics(y_val_log, m.predict(X_val_num[:, idx]), y_val)})
    topk_rows.append({"Model": mn, "Top-k features": N_NUMERIC, "Log RMSE": full_rmse})
    log(f"top-k study done for {mn}")
topk = pd.DataFrame(topk_rows); save_table(topk, "13_topk_feature_curve")
fig = plt.figure(figsize=(7, 4.5))
for mn in models:
    s = topk[topk["Model"] == mn].sort_values("Top-k features"); plt.plot(s["Top-k features"], s["Log RMSE"], marker="o", label=mn)
plt.xlabel("Number of top features used"); plt.ylabel("Validation log-RMSE"); plt.title("Accuracy vs number of numeric features"); plt.legend()
plt.tight_layout(); save_fig(fig, "13_topk_feature_curve"); plt.show()
display(topk.pivot(index="Top-k features", columns="Model", values="Log RMSE").style.format("{:.4f}"))

# %% [Notebook cell 38]
BENCH = min(5_000, len(y_val)); X_bench = X_val_num[:BENCH]
eff_rows = []
for name, model in models.items():
    model.predict(X_bench[:100])
    times = []
    for _ in range(3):
        t = time.perf_counter(); model.predict(X_bench); times.append(time.perf_counter() - t)
    med = float(np.median(times))
    size = len(pickle.dumps(model, protocol=4)) / 1024**2
    eff_rows.append({"Model": name, "Full-train fit (s)": fit_times[name], f"Predict {BENCH:,} rows (s)": med,
                     "Inference (ms / row)": med / BENCH * 1000, "Serialized size (MB)": size})
efficiency_results = pd.DataFrame(eff_rows); save_table(efficiency_results, "14_efficiency")
display(efficiency_results.style.format({"Full-train fit (s)": "{:.1f}", f"Predict {BENCH:,} rows (s)": "{:.4f}",
                                         "Inference (ms / row)": "{:.5f}", "Serialized size (MB)": "{:.2f}"}))

# Complexity: number of trees and nodes (XGBoost nodes counted from the text dump, which is fast)
cx = []
for name, model in models.items():
    if name == "XGBoost":
        nodes = pd.Series([len(d.strip().split("\n")) for d in model.get_booster().get_dump()])
    else:
        nodes = pd.Series([e.tree_.node_count for e in np.asarray(model.estimators_, dtype=object).ravel() if hasattr(e, "tree_")])
    cx.append({"Model": name, "Fitted trees": len(nodes), "Total tree nodes": int(nodes.sum()), "Mean nodes per tree": float(nodes.mean())})
complexity_results = pd.DataFrame(cx); save_table(complexity_results, "15_complexity")
display(complexity_results.style.format({"Fitted trees": "{:,.0f}", "Total tree nodes": "{:,.0f}", "Mean nodes per tree": "{:.1f}"}))

tradeoff = validation_results[["Model", "Log RMSE"]].merge(efficiency_results, on="Model")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (col, lab) in zip(axes, [("Full-train fit (s)", "Training time (s)"), (f"Predict {BENCH:,} rows (s)", "Inference time (s)"), ("Serialized size (MB)", "Size (MB)")]):
    ax.scatter(tradeoff[col], tradeoff["Log RMSE"], s=75)
    for _, r in tradeoff.iterrows(): ax.annotate(r["Model"], (r[col], r["Log RMSE"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel(lab); ax.set_ylabel("Validation log-RMSE")
fig.suptitle("Validation accuracy vs computational cost"); plt.tight_layout(); save_fig(fig, "14_accuracy_vs_cost"); plt.show()

# %% [Notebook cell 40]
sr = np.random.default_rng(RANDOM_STATE).choice(len(y_val_log), size=min(STAGED_ROWS, len(y_val_log)), replace=False)
Xs, ys = X_val_num[sr], y_val_log[sr]
rmse = lambda p: mean_squared_error(ys, p) ** 0.5
staged = {}
xm = models["XGBoost"]; ks = np.unique(np.linspace(1, XGB_ROUNDS, 25).astype(int))
staged["XGBoost"] = (ks, [rmse(xm.predict(Xs, iteration_range=(0, int(k)))) for k in ks])
gm = models["Gradient Boosting"]; g_err = [rmse(p) for p in gm.staged_predict(Xs)]
staged["Gradient Boosting"] = (np.arange(1, len(g_err) + 1), g_err)
am = models["AdaBoost"]; a_err = [rmse(p) for p in am.staged_predict(Xs)]
staged["AdaBoost"] = (np.arange(1, len(a_err) + 1), a_err)
fig = plt.figure(figsize=(8, 4.5))
for n, (k, e) in staged.items(): plt.plot(k, e, label=n)
plt.xscale("log"); plt.xlabel("Number of boosting rounds (log scale)"); plt.ylabel("Validation log-RMSE"); plt.title("Convergence of the three boosting models"); plt.legend()
plt.tight_layout(); save_fig(fig, "15_error_vs_rounds"); plt.show()
save_table(pd.concat({n: pd.DataFrame({"rounds": k, "val_log_rmse": e}) for n, (k, e) in staged.items()}, names=["Model"]).reset_index(level=0), "16_error_vs_rounds")

# %% [Notebook cell 42]
lc_order = np.random.default_rng(RANDOM_STATE).permutation(len(y_train_log))
lc_rows = []
for n in [s for s in LC_SIZES if s < len(y_train_log)]:
    idx = lc_order[:n]
    for name, model in models.items():
        t = time.perf_counter(); m = clone(model).fit(X_train_num[idx], y_train_log[idx]); ft = time.perf_counter() - t
        lc_rows.append({"Model": name, "Train rows": n, "Fit seconds": ft, "Val log-RMSE": mean_squared_error(y_val_log, m.predict(X_val_num)) ** 0.5})
    log(f"learning curve: {n:,} rows done")
for name in models:
    lc_rows.append({"Model": name, "Train rows": len(y_train_log), "Fit seconds": fit_times[name],
                    "Val log-RMSE": mean_squared_error(y_val_log, validation_predictions_log[name]) ** 0.5})
lc = pd.DataFrame(lc_rows); save_table(lc, "17_learning_curve")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name in models:
    s = lc[lc["Model"] == name]
    axes[0].plot(s["Train rows"], s["Val log-RMSE"], marker="o", label=name); axes[1].plot(s["Train rows"], s["Fit seconds"], marker="o", label=name)
for ax, yl in zip(axes, ("Validation log-RMSE", "Fit time (s)")):
    ax.set_xscale("log"); ax.set_xlabel("Training rows (log scale)"); ax.set_ylabel(yl); ax.legend()
axes[1].set_yscale("log"); fig.suptitle("Learning curves"); plt.tight_layout(); save_fig(fig, "17_learning_curve"); plt.show()
display(lc.pivot(index="Train rows", columns="Model", values="Val log-RMSE").style.format("{:.4f}"))

# %% [Notebook cell 44]
test_predictions_log = {n: m.predict(X_test_num) for n, m in models.items()}

# Refit the chosen configurations on train + validation (settings are fixed; rounds scaled x1.1 for ~12% more data).
REFIT_ALL_ON_TRAIN_VAL = True      # False = only XGBoost is refit (saves ~20+ minutes)
X_trval = np.vstack([X_train_num, X_val_num]); y_trval = np.concatenate([y_train_log, y_val_log])
trval_models = {}
t = time.perf_counter()
trval_models["XGBoost"] = XGBRegressor(n_estimators=int(round(XGB_ROUNDS * 1.1)), **XGB_FINAL_PARAMS).fit(X_trval, y_trval)
log(f"XGBoost train+val refit: {time.perf_counter()-t:.1f}s")
if REFIT_ALL_ON_TRAIN_VAL:
    for name in ("AdaBoost", "Gradient Boosting"):
        n_used = len(models[name].estimators_)
        t = time.perf_counter()
        trval_models[name] = clone(models[name]).set_params(n_estimators=int(round(n_used * 1.1))).fit(X_trval, y_trval)
        log(f"{name} train+val refit ({int(round(n_used * 1.1))} rounds): {time.perf_counter()-t:.1f}s")
trval_preds = {n: m.predict(X_test_num) for n, m in trval_models.items()}
xgb_trval, xgb_trval_pred = trval_models["XGBoost"], trval_preds["XGBoost"]

test_results = pd.DataFrame([{"Model": n, **regression_metrics(y_test_log, p, y_test)} for n, p in test_predictions_log.items()]
                            + [{"Model": f"{n} (train+val refit)", **regression_metrics(y_test_log, p, y_test)} for n, p in trval_preds.items()]
                            ).sort_values("Log RMSE")
save_table(test_results, "18_test_results"); show(test_results)

gap = validation_results.set_index("Model")[["Log RMSE", "Dollar MAE"]].join(
    test_results.set_index("Model")[["Log RMSE", "Dollar MAE"]], lsuffix=" (val)", rsuffix=" (test)").dropna()
gap["Log RMSE change"] = gap["Log RMSE (test)"] - gap["Log RMSE (val)"]
save_table(gap.reset_index(), "19_validation_vs_test_gap"); display(gap.style.format("{:.4f}", subset=["Log RMSE (val)", "Log RMSE (test)", "Log RMSE change"]).format("${:,.0f}", subset=["Dollar MAE (val)", "Dollar MAE (test)"]))

# %% [Notebook cell 45]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True, sharey=True)
for ax, (name, pred) in zip(axes, test_predictions_log.items()):
    ax.scatter(y_test_log, pred, s=6, alpha=0.2)
    lo, hi = min(y_test_log.min(), pred.min()), max(y_test_log.max(), pred.max()); ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set(title=name, xlabel="Actual log price", ylabel="Predicted log price")
fig.suptitle("Test set: actual vs predicted"); plt.tight_layout(); save_fig(fig, "20_test_actual_vs_predicted"); plt.show()

q_test = quintile_labels(y_test)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
test_err = {}
for name, pred in {**test_predictions_log, "XGBoost (train+val refit)": xgb_trval_pred}.items():
    g = error_by_group(y_test, pred, q_test); test_err[name] = g
    axes[0].plot(g.index, g["MAE"], marker="o", label=name); axes[1].plot(g.index, g["MdAPE"] * 100, marker="o", label=name)
axes[0].set(title="Test dollar MAE by price quintile", xlabel="Quintile (low to high)", ylabel="MAE ($)")
axes[1].set(title="Test median % error by price quintile", xlabel="Quintile (low to high)", ylabel="MdAPE (%)")
for ax in axes: ax.legend(fontsize=8)
plt.tight_layout(); save_fig(fig, "21_test_error_by_quintile"); plt.show()
save_table(pd.concat(test_err, names=["Model", "Quintile"]).reset_index(), "21_test_error_by_price_quintile")

# %% [Notebook cell 47]
L = []
bv, bt = validation_results.iloc[0], test_results[test_results["Model"].isin(models)].iloc[0]
L.append("# Results summary (auto-generated)\n")
L.append(f"- Best validation model (log-RMSE): **{bv['Model']}** ({bv['Log RMSE']:.4f}); best test model among train-only models: **{bt['Model']}** ({bt['Log RMSE']:.4f}).")
tr = test_results[test_results["Model"] == "XGBoost (train+val refit)"].iloc[0]
L.append(f"- XGBoost train+val refit on test: log-RMSE {tr['Log RMSE']:.4f}, dollar MAE ${tr['Dollar MAE']:,.0f}, median % error {tr['MdAPE']:.1%}, within 20%: {tr['Within 20%']:.1%}.")
L.append(f"- XGBoost refinement (stage 1 -> stage 2) validation log-RMSE: {refine['Log RMSE'].iloc[0]:.4f} -> {refine['Log RMSE'].iloc[1]:.4f}.")
L.append("\n## Test results\n"); L.append("```\n" + test_results.round(4).to_string(index=False) + "\n```")
L.append("\n## Top-5 permutation features per model")
for n, t in permutation_tables.items(): L.append(f"- {n}: " + ", ".join(t["Feature"].head(5)))
L.append("\n## Group ablation: most useful group per model (largest increase in log-RMSE when removed)")
for n in models:
    s = ablation_results[(ablation_results["Model"] == n) & (ablation_results["Removed group"] != "None")].sort_values("Change in log-RMSE", ascending=False).iloc[0]
    L.append(f"- {n}: {s['Removed group']} ({s['Change in log-RMSE']:+.4f})")
L.append("\n## PCA: best representation per model (validation log-RMSE)")
for n in models:
    s = pca_results[pca_results["Model"] == n].sort_values("Log RMSE").iloc[0]; L.append(f"- {n}: {s['Feature configuration']} ({s['Log RMSE']:.4f})")
L.append("\n## Efficiency\n"); L.append("```\n" + efficiency_results.round(4).to_string(index=False) + "\n```")
summary_text = "\n".join(L); (RESULTS_DIR / "SUMMARY.md").write_text(summary_text); print(summary_text)

# %% [Notebook cell 48]
# ---- save models, predictions, configuration ----
for name, m in {**models, **{f"{n}_train_plus_val": m for n, m in trval_models.items()}}.items():
    joblib.dump(m, RESULTS_DIR/"models"/f"{name.lower().replace(' ', '_')}.joblib", compress=3)
pred_val = pd.DataFrame({"actual_price": y_val, **{f"pred_{n}": np.maximum(0, np.expm1(p)) for n, p in validation_predictions_log.items()}})
pred_test = pd.DataFrame({"actual_price": y_test, **{f"pred_{n}": np.maximum(0, np.expm1(p)) for n, p in test_predictions_log.items()},
                          **{f"pred_{n}_train_plus_val": np.maximum(0, np.expm1(p)) for n, p in trval_preds.items()}})
pred_val.to_csv(RESULTS_DIR/"predictions"/"validation_predictions.csv", index=False)
pred_test.to_csv(RESULTS_DIR/"predictions"/"test_predictions.csv", index=False)

config = {"n_numeric_features": N_NUMERIC, "feature_names": feature_names.tolist(), "price_floor": PRICE_FLOOR, "random_state": RANDOM_STATE,
          "quick_mode": QUICK_MODE, "tuning_sample_rows": int(len(tune_rows)), "cv_splits": CV_SPLITS, "feature_study_rows": int(len(study_rows)),
          "final_hyperparameters": {k: {a: (b if isinstance(b, (int, float, str, bool, type(None))) else str(b)) for a, b in v.items()} for k, v in final_params.items()},
          "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numpy": np.__version__, "pandas": pd.__version__},
          "total_runtime_minutes": round((time.perf_counter() - T0) / 60, 1)}
(RESULTS_DIR / "run_config.json").write_text(json.dumps(config, indent=2))
(RESULTS_DIR / "README.txt").write_text(
    "figures/      all plots (PNG)\ntables/       every result table (CSV), numbered in notebook order\n"
    "models/       fitted models (joblib)\npredictions/  validation and test predictions in dollars\n"
    "SUMMARY.md    auto-generated results summary\nrun_config.json  settings, hyperparameters, library versions\n")

zip_path = shutil.make_archive("/content/boosting_results", "zip", RESULTS_DIR)
log(f"Saved {len(list(RESULTS_DIR.rglob('*.*')))} files -> {zip_path}")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("Not running in Colab; download", zip_path, "manually.")

# %% [Notebook cell 51]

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
_prediction_map = {(f"{name} (train+validation refit)" if name in trval_preds else f"{name} (train only)"): trval_preds.get(name, test_predictions_log[name]) for name in test_predictions_log}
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

