"""Interactive dashboard for the NYC real-estate ML project results.

Run from the project folder with: streamlit run app.py
The UI reads the saved tables and held-out predictions produced by the notebooks.
"""

from pathlib import Path
from io import BytesIO
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ───────────────────────────── paths ─────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT if (ROOT / "real_estate_model_data.zip").exists() else ROOT.parent


def find_folder(*names):
    """Return the first results folder that exists (handles 'name (1)' copies)."""
    for name in names:
        if (ROOT / name).exists():
            return ROOT / name
    return ROOT / names[0]


DT = find_folder("dt_results (1)", "dt_results")
RF = find_folder("random_forest_results (1)", "random_forest_results")
BOOST = find_folder("boosting_results")

VAL_ROWS = 47_279  # validation rows (used to convert the decision-tree timing to per-row)

# ───────────────────────────── palette ─────────────────────────────
INK = "#1e2a3a"
MUTED = "#6b7a90"
LINE = "#e8ecf1"
ACCENT = "#0f766e"

COLORS = {
    "Decision Tree": "#0d9488",
    "Random Forest": "#d97706",
    "XGBoost": "#6366f1",
    "Gradient Boosting": "#0ea5e9",
    "AdaBoost": "#f43f5e",
}
FAMILY_COLORS = {"Decision Tree": "#0d9488", "Random Forest": "#d97706", "Boosting": "#6366f1"}

st.set_page_config(
    page_title="NYC Property Value Lab",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(ellipse at 15% 0%, #eef6ff 0, transparent 32rem), #f8fafc; color: {INK}; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}
.brand {{ font-weight: 700; font-size: 17px; color: {INK}; letter-spacing: -.01em; }}
.brand-sub {{ font-size: 12px; color: {MUTED}; margin: 2px 0 18px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 7px 12px; border-radius: 9px; width: 100%; transition: background .15s;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: #f1f5f9; }}
.side-label {{ font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin-bottom: 6px; }}

/* page header */
.page-head {{ margin: 0 0 28px; padding: 24px 28px; background: linear-gradient(115deg, #ffffff 0%, #f2f8fb 100%); border: 1px solid {LINE}; border-radius: 18px; box-shadow: 0 8px 26px rgba(30, 42, 58, .045); }}
.kicker {{ font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: {ACCENT}; margin-bottom: 6px; }}
.page-head h1 {{ font-size: 32px; font-weight: 700; letter-spacing: -.02em; margin: 0 0 6px; color: {INK}; padding: 0; }}
.page-head p {{ font-size: 14.5px; color: {MUTED}; margin: 0; max-width: 720px; line-height: 1.55; }}

/* section headings */
.section-title {{ font-size: 16px; font-weight: 600; color: {INK}; margin: 26px 0 2px; letter-spacing: -.01em; }}
.section-sub {{ font-size: 13px; color: {MUTED}; margin: 0 0 12px; line-height: 1.5; }}

/* cards */
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; height: 100%; }}
.kpi .label {{ font-size: 11px; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; color: {MUTED}; }}
.kpi .value {{ font-size: 25px; font-weight: 700; color: {INK}; margin: 6px 0 2px; letter-spacing: -.02em; }}
.kpi .note {{ font-size: 12.5px; color: {MUTED}; }}
.kpi .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }}

.insight {{ background: #fff; border: 1px solid {LINE}; border-left: 3px solid {ACCENT}; border-radius: 10px;
            padding: 14px 18px; font-size: 14px; line-height: 1.6; color: {INK}; margin-top: 8px; }}

div[data-testid="stMetric"] {{ background: #fff; border: 1px solid {LINE}; padding: 14px 16px; border-radius: 14px; }}
div[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
div[data-testid="stMetricValue"] {{ color: {INK}; font-weight: 700; letter-spacing: -.02em; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 8px 16px; background: transparent; }}
div[data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 8px; box-shadow: 0 5px 18px rgba(30, 42, 58, .035); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{ border-radius: 10px; font-weight: 600; }}
@media (max-width: 700px) {{ .block-container {{ padding-top: 1rem; }} .page-head {{ padding: 18px; }} .page-head h1 {{ font-size: 25px; }} }}
div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; }}
.stAlert {{ border-radius: 12px; }}
hr {{ border-color: {LINE}; }}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── data loaders ─────────────────────────────
@st.cache_data
def read_csv(path: Path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_test_predictions():
    chunks = []
    mapping = {
        "Decision Tree": (DT / "predictions/test_predictions.csv", {
            "pred_trainval_refit": "Decision Tree",
        }),
        "Random Forest": (RF / "predictions/test_predictions.csv", {
            "pred_Random Forest_train_plus_val": "Random Forest",
        }),
        "Boosting": (BOOST / "predictions/test_predictions.csv", {
            "pred_XGBoost_train_plus_val": "XGBoost",
            "pred_Gradient Boosting_train_plus_val": "Gradient Boosting",
            "pred_AdaBoost_train_plus_val": "AdaBoost",
        }),
    }
    class_path = ROOT / "test_row_property_class.csv"
    labels = pd.read_csv(class_path)["property_class"] if class_path.exists() else None
    for _, (path, columns) in mapping.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        classes = (labels.to_numpy() if labels is not None and len(labels) == len(frame)
                   else np.repeat("Class not available", len(frame)))
        for col, model in columns.items():
            if col in frame:
                chunks.append(pd.DataFrame({
                    "row": frame.index,
                    "actual": frame["actual_price"],
                    "prediction": frame[col],
                    "model": model,
                    "property_class": classes,
                }))
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


@st.cache_data
def load_comparison():
    rows = []
    bt = BOOST / "tables/18_test_results.csv"
    rt = RF / "tables/18b_test_results_with_baselines.csv"
    sources = [
        ("Decision Tree", DT / "tables/08_test_results.csv", "Train+Val → Test", "Decision Tree"),
        ("Random Forest", rt, "Random Forest (train+val refit)", "Random Forest"),
        ("Boosting", bt, "XGBoost (train+val refit)", "XGBoost"),
        ("Boosting", bt, "Gradient Boosting (train+val refit)", "Gradient Boosting"),
        ("Boosting", bt, "AdaBoost (train+val refit)", "AdaBoost"),
        ("Random Forest", rt, "Ridge (53 numeric)", "Ridge baseline"),
        ("Random Forest", rt, "ZIP-median baseline", "ZIP-median baseline"),
        ("Random Forest", rt, "Median predictor", "Median baseline"),
    ]
    for family, file, key, name in sources:
        frame = read_csv(file)
        if frame.empty:
            continue
        label_column = "Setting" if "Setting" in frame.columns else "Model"
        hit = frame[frame[label_column] == key]
        if not hit.empty:
            rec = hit.iloc[0].to_dict()
            rec["Model"] = name
            rec["Family"] = family
            rows.append(rec)
    return pd.DataFrame(rows)


@st.cache_data
def load_efficiency():
    """One tidy table of cost metrics for all five models."""
    rows = []
    cols = ["Model", "Full-train fit (s)", "Predict 5,000 rows (s)", "Inference (ms / row)"]
    for path in [BOOST / "tables/14_efficiency.csv", RF / "tables/14_efficiency.csv"]:
        frame = read_csv(path)
        if not frame.empty:
            rows.append(frame[cols])
    dt = read_csv(DT / "tables/07_efficiency.csv")
    if not dt.empty:
        pick = dt[dt["Model"] == "DT Original-53"]
        if not pick.empty:
            fit = float(pick["Fit time (s)"].iloc[0])
            inf = float(pick["Inference time val (s)"].iloc[0])  # timed on the validation set
            rows.append(pd.DataFrame([{
                "Model": "Decision Tree",
                "Full-train fit (s)": fit,
                "Predict 5,000 rows (s)": inf / VAL_ROWS * 5000,
                "Inference (ms / row)": inf / VAL_ROWS * 1000,
            }]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


@st.cache_data
def load_learning_curves():
    frames = [read_csv(BOOST / "tables/17_learning_curve.csv"), read_csv(RF / "tables/17_learning_curve.csv")]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data
def load_convergence():
    parts = []
    rf = read_csv(RF / "tables/16_error_vs_trees.csv")
    if not rf.empty:
        parts.append(rf.rename(columns={"trees": "step", "val_log_rmse": "error"}))
    bo = read_csv(BOOST / "tables/16_error_vs_rounds.csv")
    if not bo.empty:
        parts.append(bo.rename(columns={"rounds": "step", "val_log_rmse": "error"}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


@st.cache_resource
def load_live_assets(model_key):
    """Load one fitted estimator and the saved training scaler on demand."""
    with zipfile.ZipFile(DATA_ROOT / "real_estate_model_data.zip") as archive:
        scaler = joblib.load(BytesIO(archive.read("scaler.pkl")))
        feature_names = np.load(BytesIO(archive.read("feature_names.npy")), allow_pickle=True)[:53].tolist()
    model_path = {
        "Decision Tree (train+validation)": DT / "models/dt_best_trainval.joblib",
        "Random Forest (train only)": RF / "models/random_forest.joblib",
        "XGBoost (train+validation)": BOOST / "models/xgboost_train_plus_val.joblib",
        "Gradient Boosting (train+validation)": BOOST / "models/gradient_boosting_train_plus_val.joblib",
        "AdaBoost (train+validation)": BOOST / "models/adaboost_train_plus_val.joblib",
    }[model_key]
    estimator = joblib.load(model_path)
    return estimator, scaler, feature_names


# ───────────────────────────── ui helpers ─────────────────────────────
def page_header(kicker, title, subtitle):
    st.markdown(
        f'<div class="page-head"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True)


def section(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(label, value, note="", color=None):
    dot = f'<span class="dot" style="background:{color}"></span>' if color else ""
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{dot}{note}</div></div>')


def money(value):
    return f"${value:,.0f}"


def fmt_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def fmt_micro(ms):
    us = ms * 1000
    return f"{us:.2f} µs" if us < 10 else f"{us:.0f} µs"


def figure_style(fig, height=360):
    fig.update_layout(
        height=height, margin=dict(l=10, r=15, t=30, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, sans-serif", color="#52637a", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(bgcolor="white", bordercolor=LINE, font_size=12),
        colorway=list(COLORS.values()),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#f0f3f7", zeroline=False)
    return fig


def plot(fig, height=360):
    """Render a Plotly figure (works on old and new Streamlit versions)."""
    fig = figure_style(fig, height)
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


# ───────────────────────────── sidebar ─────────────────────────────
PAGES = ["Overview", "Model comparison", "Class-wise performance", "Prediction explorer",
         "Prediction studio", "Feature analysis", "Efficiency"]

with st.sidebar:
    st.markdown('<div class="brand">🏙️ Property Value Lab</div>'
                '<div class="brand-sub">NYC real estate · model results</div>', unsafe_allow_html=True)
    page = st.radio("Explore", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="side-label">Evaluation window</div>', unsafe_allow_html=True)
    st.caption("Train · 2016–2022  \nValidate · 2023  \nTest · 2024–2025")

comparison = load_comparison()
preds = load_test_predictions()

if comparison.empty:
    st.error("Model result tables are missing. Keep the results folders beside app.py and refresh the page.")
    st.stop()

ENSEMBLES = ["Decision Tree", "Random Forest", "XGBoost", "Gradient Boosting", "AdaBoost"]


# ═════════════════════════════ OVERVIEW ═════════════════════════════
if page == "Overview":
    page_header("Machine learning · New York City", "Property Value Lab",
                "A time-aware evaluation of NYC property sale prices using 53 numeric inputs. "
                "Explore model accuracy, held-out predictions, feature ablations and runtime trade-offs.")

    score = comparison[comparison["Model"].isin(ENSEMBLES)]
    best = score.sort_values("Dollar MAE").iloc[0]
    ntest = 97550
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned transactions", "545,703", "2016–2025", delta_color="off")
    c2.metric("Inputs per model", "53", "numeric features", delta_color="off")
    c3.metric("Held-out test rows", f"{ntest:,}", "2024–2025", delta_color="off")
    c4.metric("Lowest test MAE", money(best["Dollar MAE"]), str(best["Model"]), delta_color="off")

    left, right = st.columns([1.25, 1])
    with left:
        section("Test-set error by model", "Lower is better. Dollar MAE is in original sale-price units.")
        ordered = score.sort_values("Dollar MAE")
        chart = px.bar(ordered, x="Model", y="Dollar MAE", color="Family", color_discrete_map=FAMILY_COLORS,
                       text=ordered["Dollar MAE"].map(lambda x: f"${x / 1e6:.2f}M"))
        chart.update_traces(textposition="outside", cliponaxis=False)
        chart.update_yaxes(title="Mean absolute error ($)", tickprefix="$", tickformat=".2s")
        chart.update_xaxes(title="")
        plot(chart, 380)
    with right:
        section("How the evaluation is set up", "Chronological partitions preserve the direction of time.")
        timeline = go.Figure(go.Bar(
            x=[389140, 47279, 97550], y=["Train · 2016–22", "Validation · 2023", "Test · 2024–25"],
            orientation="h", marker_color=["#1e3a5f", "#0d9488", "#f59e0b"],
            text=["389,140", "47,279", "97,550"], textposition="inside"))
        timeline.update_layout(showlegend=False, xaxis_title="Usable transactions after the $1,000 cutoff",
                               yaxis_title="", bargap=.4)
        timeline.update_yaxes(autorange="reversed")
        plot(timeline, 380)
    st.info("The primary comparison uses each selected model refit on training plus validation data, then scored "
            "once on the same untouched 2024–2025 test rows. Runtimes depend on the execution environment.")


# ═════════════════════════════ MODEL COMPARISON ═════════════════════════════
elif page == "Model comparison":
    page_header("Accuracy", "Compare model performance",
                "Pick a metric to compare every model family on the common held-out test set.")
    metric_options = {"Dollar MAE": "Dollar MAE", "Dollar RMSE": "Dollar RMSE", "Log RMSE": "Log RMSE",
                      "Log R²": "Log R2", "Dollar R²": "Dollar R2", "Median % error": "MdAPE", "Within 20%": "Within 20%"}
    metric_label = st.selectbox("Metric", list(metric_options))
    metric = metric_options[metric_label]
    models = comparison[comparison["Model"].isin(ENSEMBLES + ["Ridge baseline", "ZIP-median baseline", "Median baseline"])].copy()
    ascending = metric not in ["Dollar R2", "Log R2", "Within 20%"]
    models = models.sort_values(metric, ascending=ascending)
    chart = px.bar(models, x="Model", y=metric, color="Family", color_discrete_map=FAMILY_COLORS,
                   hover_data=["Dollar MAE", "Dollar RMSE", "Log RMSE", "MdAPE", "Within 20%"])
    chart.update_xaxes(title="")
    chart.update_yaxes(title=metric_label)
    if metric in ["Within 20%", "MdAPE", "Dollar R2"]:
        chart.update_yaxes(tickformat=".0%")
    elif metric.startswith("Dollar"):
        chart.update_yaxes(tickprefix="$", tickformat=".2s")
    elif metric == "Log R2":
        chart.update_yaxes(tickformat=".2f")
    plot(chart, 430)

    show = models[["Model", "Log RMSE", "Log R2", "Dollar MAE", "Dollar RMSE", "Dollar R2", "MdAPE", "Within 10%", "Within 20%"]].copy()
    show = show.rename(columns={"Log R2": "Log R²", "Dollar R2": "Dollar R²"})
    for col in ["MdAPE", "Within 10%", "Within 20%", "Dollar R²"]:
        show[col] = show[col].map(lambda x: f"{x:.1%}")
    for col in ["Dollar MAE", "Dollar RMSE"]:
        show[col] = show[col].map(money)
    show["Log RMSE"] = show["Log RMSE"].map(lambda x: f"{x:.3f}")
    show["Log R²"] = show["Log R²"].map(lambda x: f"{x:.3f}")
    table(show)
    st.caption("MdAPE is median absolute percentage error. ‘Within 20%’ is the share of test predictions whose "
               "absolute percentage error is at most 20%.")


# ═════════════════════════════ CLASS-WISE ═════════════════════════════
elif page == "Class-wise performance":
    page_header("Accuracy", "Performance by property class",
                "Compare the models within each group on the same held-out 2024–2025 sales.")
    class_metrics = read_csv(ROOT / "classwise_test_metrics.csv")
    if class_metrics.empty:
        st.warning("Class-wise results were not found. Keep classwise_test_metrics.csv beside app.py.")
        st.stop()
    model_options = class_metrics["Model"].drop_duplicates().tolist()
    defaults = [m for m in ["XGBoost", "Random Forest", "Decision Tree"] if m in model_options]
    f1, f2 = st.columns([2, 1])
    selected_models = f1.multiselect("Models", model_options, default=defaults)
    metric_options = {"Dollar MAE": "Dollar MAE", "Dollar RMSE": "Dollar RMSE", "Dollar R²": "Dollar R2",
                      "Median % error": "MdAPE", "Within 20%": "Within 20%"}
    metric_label = f2.selectbox("Compare by", list(metric_options))
    metric = metric_options[metric_label]
    view = class_metrics[class_metrics["Model"].isin(selected_models)].copy()
    if view.empty:
        st.info("Choose one or more models to see the comparison.")
    else:
        chart = px.bar(view, x="Property class group", y=metric, color="Model", barmode="group",
                       color_discrete_map=COLORS,
                       hover_data={"Rows": True, "Dollar MAE": ":$,.0f", "Dollar RMSE": ":$,.0f",
                                   "Dollar R2": ":.3f", "MdAPE": ":.1%", "Within 20%": ":.1%"})
        chart.update_xaxes(title="")
        chart.update_yaxes(title=metric_label)
        if metric == "Dollar R2":
            chart.update_yaxes(tickformat=".2f")
        elif metric in ["MdAPE", "Within 20%"]:
            chart.update_yaxes(tickformat=".0%")
        else:
            chart.update_yaxes(tickprefix="$", tickformat=".2s")
        plot(chart, 410)
        shown = view[["Model", "Property class group", "Rows", "Dollar MAE", "Dollar RMSE", "Dollar R2", "MdAPE", "Within 20%"]].copy()
        shown = shown.rename(columns={"Dollar R2": "Dollar R²", "MdAPE": "Median % error"})
        for col in ["Dollar MAE", "Dollar RMSE"]:
            shown[col] = shown[col].map(money)
        shown["Dollar R²"] = shown["Dollar R²"].map(lambda v: f"{v:.3f}")
        for col in ["Median % error", "Within 20%"]:
            shown[col] = shown[col].map(lambda v: f"{v:.1%}")
        table(shown)
    st.info("A/B residential properties score substantially better than C/D/R condo/co-op properties. The "
            "train+validation XGBoost refit has dollar R² 0.751 and median percentage error 18.9% on A/B, versus "
            "dollar R² 0.100 and median percentage error 26.4% on C/D/R. The ‘other or missing’ group is smaller "
            "and less predictable.")
    st.caption("A/B and C/D/R groups are assigned from the first building-class letter. Metrics use the saved "
               "held-out predictions; the additional diagnostics did not retrain the original models.")


# ═════════════════════════════ PREDICTION EXPLORER ═════════════════════════════
elif page == "Prediction explorer":
    page_header("Held-out predictions", "Prediction explorer",
                "Inspect a held-out property case, filter by building class, and compare estimates from the refitted models.")
    if preds.empty:
        st.warning("Prediction files were not found.")
        st.stop()
    model_options = list(preds["model"].drop_duplicates())
    f1, f2 = st.columns(2)
    model = f1.selectbox("Prediction model", model_options,
                         index=model_options.index("XGBoost") if "XGBoost" in model_options else 0)
    subset = preds[preds["model"] == model].reset_index(drop=True)
    available_classes = ["All property classes"] + sorted(subset["property_class"].dropna().unique().tolist())
    class_choice = f2.selectbox("Property class", available_classes)
    if class_choice != "All property classes":
        subset = subset[subset["property_class"] == class_choice].reset_index(drop=True)
    actuals = subset["actual"].dropna()
    lo = float(actuals.min())
    hi = float(actuals.max())
    price_range = st.slider("Actual sale-price range", min_value=int(lo), max_value=int(hi),
                            value=(int(lo), int(hi)), step=50000, format="$%d")
    subset = subset[subset["actual"].between(*price_range)].reset_index(drop=True)
    if subset.empty:
        st.info("No test cases in this price range.")
        st.stop()
    case_mode = st.radio("Choose a test example", ["Typical error (median)", "Largest error", "Choose row"], horizontal=True)
    pct_errors = (subset["prediction"] - subset["actual"]).abs() / subset["actual"].clip(lower=1)
    if case_mode == "Typical error (median)":
        selected = int((pct_errors - pct_errors.median()).abs().idxmin())
    elif case_mode == "Largest error":
        selected = int(pct_errors.idxmax())
    else:
        selected = st.slider("Test case row", 0, max(len(subset) - 1, 1), 0)
    hide_actual = st.toggle("Hide actual sale price", value=False,
                            help="Useful for presenting a prediction before revealing the held-out outcome.")
    case = subset.iloc[selected]
    pred = float(case["prediction"])
    actual = float(case["actual"])
    error = (pred - actual) / actual if actual else 0
    a, b, c = st.columns(3)
    a.metric("Model estimate", money(pred))
    b.metric("Actual sale price", "Hidden" if hide_actual else money(actual))
    error_direction = "Overestimate" if error > 0 else "Underestimate" if error < 0 else "Exact"
    c.metric("Absolute % error", "Hidden" if hide_actual else f"{abs(error):.1%}",
             None if hide_actual else error_direction, delta_color="off")
    st.caption("Saved predictions for held-out 2024–2025 test sales. The model predicts log1p(price) and the app "
               "converts back to dollars with expm1. Absolute % error = |estimate − actual| ÷ actual. A large "
               "case error can happen even when the model's overall median percentage error is much lower.")
    left, right = st.columns([1, 1.4])
    with left:
        section("Prediction vs actual", "A case-level view of this held-out observation.")
        labels = ["Estimate"] if hide_actual else ["Actual", "Estimate"]
        vals = [pred] if hide_actual else [actual, pred]
        chart = go.Figure(go.Bar(x=labels, y=vals, marker_color=["#0d9488"] if hide_actual else ["#cbd5e1", "#0d9488"],
                                 text=[money(v) for v in vals], textposition="outside"))
        chart.update_yaxes(title="Sale price ($)", tickprefix="$", tickformat=".2s")
        plot(chart, 340)
    with right:
        section("Held-out test pattern", "Each dot is one test transaction. Hover to inspect actual and predicted values.")
        sample = subset.sample(min(2200, len(subset)), random_state=42)
        scat = px.scatter(sample, x="actual", y="prediction", opacity=.4, color_discrete_sequence=["#0d9488"],
                          hover_data={"actual": ":$,.0f", "prediction": ":$,.0f"})
        upper = max(float(sample.actual.max()), float(sample.prediction.max()))
        scat.add_shape(type="line", x0=0, y0=0, x1=upper, y1=upper, line=dict(color="#f43f5e", dash="dash", width=2))
        scat.update_xaxes(title="Actual price ($)", tickprefix="$", tickformat=".2s")
        scat.update_yaxes(title="Predicted price ($)", tickprefix="$", tickformat=".2s")
        plot(scat, 340)
    st.download_button("Download this model's held-out predictions", subset.to_csv(index=False),
                       file_name=f"{model.lower().replace(' ', '_')}_test_predictions.csv", mime="text/csv")


# ═════════════════════════════ PREDICTION STUDIO ═════════════════════════════
elif page == "Prediction studio":
    page_header("Scenario", "Prediction studio",
                "Change the property inputs and run a saved model. All 53 numeric inputs are passed through the "
                "project's saved training scaler.")
    st.warning("This is a classroom scenario estimate, not a property appraisal. The model was trained on numeric "
               "fields only; the displayed default values are training-set means.")
    choices = [
        "XGBoost (train+validation)", "Decision Tree (train+validation)",
        "Gradient Boosting (train+validation)", "AdaBoost (train+validation)",
    ]
    model_key = st.selectbox("Estimator", choices)
    group_names = {
        "Location and districts": ["borough_sales", "zip_code", "community_board", "council_district", "schooldist", "policeprct", "healtharea", "sanitdistrict", "healthcenterdistrict", "property_lat", "property_lon"],
        "Building size and capacity": ["residential_units", "commercial_units", "total_units", "gross_square_feet", "lotarea", "bldgarea", "comarea", "resarea", "officearea", "retailarea", "garagearea", "strgearea", "factryarea", "otherarea", "numbldgs", "numfloors", "unitsres", "unitstotal", "lotfront", "lotdepth", "bldgfront", "bldgdepth"],
        "Property classification and zoning": ["tax_class_at_time_of_sale", "landuse", "easements", "areasource", "proxcode", "lottype", "bsmtcode", "builtfar", "residfar", "commfar", "facilfar", "affresfar", "mnffar"],
        "Age and transaction year": ["year_built", "yearbuilt", "yearalter1", "yearalter2", "sale_year", "building_age", "residential_area_ratio"],
    }
    try:
        with zipfile.ZipFile(DATA_ROOT / "real_estate_model_data.zip") as archive:
            scaler_default = joblib.load(BytesIO(archive.read("scaler.pkl")))
            default_features = np.load(BytesIO(archive.read("feature_names.npy")), allow_pickle=True)[:53].tolist()
    except Exception as exc:
        st.error(f"The prepared data archive could not be read: {exc}")
        st.stop()
    defaults = dict(zip(default_features, scaler_default.mean_))
    with st.form("scenario_inputs"):
        st.caption("The main scenario controls are shown below. Expand the groups to edit every numeric input used by the model.")
        values = {}
        primary = ["gross_square_feet", "lotarea", "bldgarea", "numfloors", "unitstotal", "unitsres",
                   "building_age", "sale_year", "zip_code", "property_lat", "property_lon"]
        cols = st.columns(3)
        for i, name in enumerate(primary):
            if name in defaults:
                values[name] = cols[i % 3].number_input(name.replace("_", " ").title(), value=float(defaults[name]),
                                                        format="%.3f", help="Raw input units as stored in the project data.")
        remaining = [n for n in default_features if n not in values]
        for group, names in group_names.items():
            names = [n for n in names if n in remaining]
            if not names:
                continue
            with st.expander(group, expanded=False):
                gcols = st.columns(3)
                for i, name in enumerate(names):
                    values[name] = gcols[i % 3].number_input(name.replace("_", " ").title(),
                                                             value=float(defaults[name]), format="%.3f")
        ungrouped = [n for n in default_features if n not in values]
        if ungrouped:
            with st.expander("Other model inputs", expanded=False):
                gcols = st.columns(3)
                for i, name in enumerate(ungrouped):
                    values[name] = gcols[i % 3].number_input(name.replace("_", " ").title(),
                                                             value=float(defaults[name]), format="%.3f")
        try:
            run = st.form_submit_button("Estimate with selected model", type="primary", width="stretch")
        except TypeError:
            run = st.form_submit_button("Estimate with selected model", type="primary", use_container_width=True)
    if run:
        try:
            estimator, scaler, feature_names = load_live_assets(model_key)
            raw = np.asarray([[values[name] for name in feature_names]], dtype=np.float64)
            scaled = scaler.transform(raw)
            estimate = max(0.0, float(np.expm1(estimator.predict(scaled)[0])))
            st.success(f"Estimated sale price: {money(estimate)}")
            st.caption(f"Estimator: {model_key}. The saved model predicts log1p(price); the result is converted back to dollars with expm1.")
        except Exception as exc:
            if "libomp.dylib" in str(exc) or "OpenMP runtime" in str(exc):
                st.error("XGBoost needs the macOS OpenMP runtime. In Terminal, run `brew install libomp`, then restart the dashboard.")
            else:
                st.error(f"Could not run this saved model: {exc}")
    st.caption("Random Forest live inference is disabled because its saved estimator is very large. "
               "Its held-out predictions and evaluation results remain available on the results pages.")


# ═════════════════════════════ FEATURE ANALYSIS ═════════════════════════════
elif page == "Feature analysis":
    page_header("Explainability", "Feature analysis",
                "Ablation tests show how much model error rises when a feature group is removed.")
    fam = st.selectbox("Model family", ["Boosting", "Random Forest", "Decision Tree"])
    if fam == "Boosting":
        frame = read_csv(BOOST / "tables/12_group_ablation.csv")
        pick = st.selectbox("Boosting model", frame.Model.drop_duplicates().tolist())
        frame = frame[frame.Model == pick]
    elif fam == "Random Forest":
        frame = read_csv(RF / "tables/12_group_ablation.csv")
        pick = "Random Forest"
    else:
        frame = read_csv(DT / "tables/05_permutation_importance.csv")
        st.caption("Decision-tree permutation importance is shown here; the saved tree experiment does not include "
                   "the grouped-ablation table used for the ensembles.")
        if not frame.empty:
            feature_col = next((c for c in frame.columns if "feature" in c.lower()), frame.columns[0])
            value_col = next((c for c in frame.columns if "importance" in c.lower() or "increase" in c.lower()), frame.columns[-1])
            frame = frame.sort_values(value_col, ascending=False).head(12)
            chart = px.bar(frame.sort_values(value_col), x=value_col, y=feature_col, orientation="h",
                           color_discrete_sequence=["#0d9488"])
            chart.update_layout(xaxis_title="Permutation importance", yaxis_title="")
            plot(chart, 450)
        st.info("Across the ensemble group-ablation studies, removing size and capacity features caused the largest "
                "increase in log-RMSE. PCA with all 53 numeric inputs performed better than the tested reduced "
                "representations for these tree ensembles.")
        st.stop()
    base = frame[frame.Configuration == "All numeric features"].iloc[0]
    impact = frame[frame.Configuration != "All numeric features"].copy()
    chart = px.bar(impact.sort_values("Change in log-RMSE"), x="Change in log-RMSE", y="Removed group", orientation="h",
                   color="Change in log-RMSE", color_continuous_scale=["#bfe6df", "#0f766e"],
                   hover_data=["Features remaining", "Log RMSE"])
    chart.update_layout(xaxis_title="Increase in validation log-RMSE after removal (larger = more useful group)",
                        yaxis_title="", coloraxis_showscale=False)
    plot(chart, 380)
    st.caption(f"Reference model with all 53 features: validation log-RMSE {base['Log RMSE']:.3f}. Feature importance "
               "is model-specific; these values should not be treated as causal effects.")
    left, right = st.columns(2)
    with left:
        section("Consensus signals", "Strong recurring predictors in saved permutation rankings.")
        st.markdown("- **Size and capacity:** gross floor area, building area, residential and total units.\n"
                    "- **Location:** longitude and administrative/geographic codes.\n"
                    "- **Building attributes:** age, land use and zoning-related fields.")
    with right:
        section("PCA takeaway", "The 95% variance representation uses 30 components for the decision tree; "
                                "ensemble studies compare full and reduced numeric representations.")
        pca = read_csv(BOOST / "tables/11_pca_comparison.csv")
        if not pca.empty:
            pc = px.bar(pca, x="Model", y="Log RMSE", color="Feature configuration", barmode="group",
                        color_discrete_sequence=["#0d9488", "#6366f1", "#f59e0b"])
            plot(pc, 290)


# ═════════════════════════════ EFFICIENCY ═════════════════════════════
elif page == "Efficiency":
    section("Cost vs accuracy", "How long each model takes to fit and predict, and what those costs buy in test accuracy.")

    eff = load_efficiency()
    if eff.empty:
        st.warning("Efficiency tables were not found. Keep the results folders beside app.py.")
        st.stop()

    ensemble_names = ["Decision Tree", "Random Forest", "XGBoost", "Gradient Boosting", "AdaBoost"]
    acc = comparison[comparison["Model"].isin(ensemble_names)][["Model", "Dollar MAE", "Log RMSE", "Within 20%"]]
    data = eff.merge(acc, on="Model", how="left")
    data["Fit (s)"] = data["Full-train fit (s)"]
    data["Predict µs"] = data["Inference (ms / row)"] * 1000
    data = data.sort_values("Fit (s)").reset_index(drop=True)

    fastest_fit = data.loc[data["Fit (s)"].idxmin()]
    slowest_fit = data.loc[data["Fit (s)"].idxmax()]
    fastest_pred = data.loc[data["Predict µs"].idxmin()]
    most_accurate = data.loc[data["Dollar MAE"].idxmin()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fastest to train", fmt_time(fastest_fit["Fit (s)"]), fastest_fit["Model"], delta_color="off")
    c2.metric("Fastest prediction", f"{fastest_pred['Predict µs']:.2f} µs / row", fastest_pred["Model"], delta_color="off")
    c3.metric("Lowest test MAE", money(most_accurate["Dollar MAE"]), most_accurate["Model"], delta_color="off")
    c4.metric("Slowest to train", fmt_time(slowest_fit["Fit (s)"]), slowest_fit["Model"], delta_color="off")

    section("Accuracy vs training cost", "Models toward the lower-left combine lower test error with shorter fit times.")
    fig = go.Figure()
    for _, row in data.dropna(subset=["Dollar MAE"]).iterrows():
        fig.add_trace(go.Scatter(
            x=[row["Fit (s)"]], y=[row["Dollar MAE"]], mode="markers+text", name=row["Model"],
            text=[row["Model"]], textposition="top center", textfont=dict(color="#1e2a3a", size=11),
            marker=dict(size=16, color=COLORS.get(row["Model"], "#0f766e"), line=dict(color="white", width=2)),
            hovertemplate=(f"<b>{row['Model']}</b><br>Training time: {fmt_time(row['Fit (s)'])}"
                           f"<br>Test MAE: {money(row['Dollar MAE'])}"
                           f"<br>Within 20%: {row['Within 20%']:.1%}<extra></extra>")))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(type="log", title="Training time (log scale; lower is faster)",
                     tickvals=[10, 30, 100, 300, 1000, 3000],
                     ticktext=["10 s", "30 s", "100 s", "5 min", "17 min", "50 min"],
                     range=[np.log10(5), np.log10(4500)], showgrid=True, gridcolor="#f0f3f7")
    ymin, ymax = data["Dollar MAE"].min(), data["Dollar MAE"].max()
    pad = (ymax - ymin) * .3 or 1
    fig.update_yaxes(title="Test error · Dollar MAE (lower is better)", tickprefix="$", tickformat=".3s",
                     range=[max(0, ymin-pad), ymax+pad])
    st.plotly_chart(figure_style(fig, 420), use_container_width=True)

    section("Where the time goes", "Both comparisons use a log scale so the differences remain readable.")
    left, right = st.columns(2)
    with left:
        d = data.sort_values("Fit (s)", ascending=True)
        chart = go.Figure(go.Bar(x=d["Fit (s)"], y=d["Model"], orientation="h",
                                 marker_color=[COLORS.get(m, "#0f766e") for m in d["Model"]],
                                 text=[fmt_time(v) for v in d["Fit (s)"]], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{y}: %{text}<extra></extra>"))
        chart.update_xaxes(type="log", title="Training time (log scale)", showgrid=True, gridcolor="#f0f3f7")
        chart.update_layout(title=dict(text="Training time", x=0), yaxis_title="", bargap=.35)
        st.plotly_chart(figure_style(chart, 330), use_container_width=True)
    with right:
        d = data.sort_values("Predict µs", ascending=True)
        chart = go.Figure(go.Bar(x=d["Predict µs"], y=d["Model"], orientation="h",
                                 marker_color=[COLORS.get(m, "#0f766e") for m in d["Model"]],
                                 text=[f"{v:.2f} µs" for v in d["Predict µs"]], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{y}: %{text} per row<extra></extra>"))
        chart.update_xaxes(type="log", title="Prediction time per row (log scale)", showgrid=True, gridcolor="#f0f3f7")
        chart.update_layout(title=dict(text="Prediction time per row", x=0), yaxis_title="", bargap=.35)
        st.plotly_chart(figure_style(chart, 330), use_container_width=True)

    section("How cost scales", "See how training-set size and tree count affect validation performance and runtime.")
    tab1, tab2 = st.tabs(["More training data", "More trees / rounds"])
    with tab1:
        lc = load_learning_curves()
        if lc.empty:
            st.info("Learning-curve results were not found.")
        else:
            view = st.radio("Show", ["Validation error", "Training time"], horizontal=True, key="efficiency_lc_view")
            ycol = "Val log-RMSE" if view == "Validation error" else "Fit seconds"
            line = px.line(lc, x="Train rows", y=ycol, color="Model", markers=True, color_discrete_map=COLORS)
            line.update_traces(line=dict(width=2.5), marker=dict(size=7))
            line.update_xaxes(type="log", title="Training rows (log scale)", showgrid=True, gridcolor="#f0f3f7")
            line.update_yaxes(title="Validation log-RMSE (lower is better)" if view == "Validation error" else "Fit time (seconds, log scale)")
            if view == "Training time": line.update_yaxes(type="log")
            st.plotly_chart(figure_style(line, 380), use_container_width=True)
            st.caption("These learning curves use the saved experiment samples. Runtime increases with more rows, while error improvements tend to taper off.")
    with tab2:
        cv = load_convergence()
        if cv.empty:
            st.info("Tree/round convergence results were not found.")
        else:
            line = px.line(cv, x="step", y="error", color="Model", markers=True, color_discrete_map=COLORS)
            line.update_traces(line=dict(width=2.5), marker=dict(size=6))
            line.update_xaxes(type="log", title="Trees / boosting rounds (log scale)", showgrid=True, gridcolor="#f0f3f7")
            line.update_yaxes(title="Validation log-RMSE (lower is better)")
            st.plotly_chart(figure_style(line, 380), use_container_width=True)
            st.caption("The curves show how validation error changes as each ensemble adds trees or boosting rounds.")

    section("Summary")
    shown = pd.DataFrame({
        "Model": data["Model"],
        "Training time": data["Fit (s)"].map(fmt_time),
        "Predict 5,000 rows": data["Predict 5,000 rows (s)"].map(lambda v: f"{v*1000:.1f} ms" if v < 1 else f"{v:.2f} s"),
        "Per row": data["Predict µs"].map(lambda v: f"{v:.2f} µs"),
        "Test MAE": data["Dollar MAE"].map(money),
        "Within 20%": data["Within 20%"].map(lambda v: f"{v:.1%}"),
    })
    st.dataframe(shown, hide_index=True, use_container_width=True)

    xgb = data[data["Model"] == "XGBoost"]
    gbm = data[data["Model"] == "Gradient Boosting"]
    rf = data[data["Model"] == "Random Forest"]
    ada = data[data["Model"] == "AdaBoost"]
    tree = data[data["Model"] == "Decision Tree"]
    notes = []
    if not xgb.empty and not gbm.empty and not rf.empty:
        xfit = float(xgb["Fit (s)"].iloc[0])
        notes.append(f"XGBoost had the lowest test MAE and trained in {fmt_time(xfit)} in the recorded runs; those timing ratios are approximate across separate notebook sessions.")
    if not ada.empty:
        notes.append(f"AdaBoost predicted fastest per row ({ada['Predict µs'].iloc[0]:.2f} µs), with the highest test error among the ensembles.")
    if not tree.empty:
        notes.append(f"The single Decision Tree had the shortest fit time ({fmt_time(tree['Fit (s)'].iloc[0])}).")
    if notes:
        st.info(" ".join(notes))
    st.caption("Fit times are single final-model fits on the training split; they exclude tuning and other notebook analysis. Decision Tree prediction speed was timed on the 2023 validation batch and converted to per-row. Times vary with hardware and library versions. The runs also use different tree counts: XGBoost 363 rounds, AdaBoost 9 rounds, Gradient Boosting 600 rounds, and Random Forest 300 trees.")

st.markdown("---")
st.caption("Course project dashboard · Model artifacts and evaluation tables generated by the supplied notebooks · "
           "For academic analysis, not a professional property appraisal")


