import io
import json
import pickle
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from plotly.subplots import make_subplots

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# =====================================================================
# PAGE SETUP
# =====================================================================
st.set_page_config(page_title="Data Analysis Studio", page_icon="📊", layout="wide")

PALETTE = ["#6366f1", "#06b6d4", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE

# =====================================================================
# STYLE: animated background, glass card, professional colours
# =====================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

/* ---------- animated background ---------- */
.stApp {
    background: linear-gradient(-45deg, #0b1020, #1e1b4b, #0c4a6e, #134e4a, #1e1b4b);
    background-size: 400% 400%;
    animation: bgShift 22s ease infinite;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.stApp::before, .stApp::after {
    content: ""; position: fixed; border-radius: 50%;
    filter: blur(90px); opacity: 0.45; z-index: 0; pointer-events: none;
}
.stApp::before {
    width: 520px; height: 520px; background: #6366f1; top: -140px; left: -140px;
    animation: floatA 16s ease-in-out infinite;
}
.stApp::after {
    width: 560px; height: 560px; background: #06b6d4; bottom: -180px; right: -160px;
    animation: floatB 19s ease-in-out infinite;
}
@keyframes floatA { 0%,100% { transform: translate(0,0); } 50% { transform: translate(180px,140px); } }
@keyframes floatB { 0%,100% { transform: translate(0,0); } 50% { transform: translate(-200px,-120px); } }

[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }

/* ---------- main glass card ---------- */
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1400px;
    margin: 1.2rem auto;
    background: rgba(255, 255, 255, 0.95);
    border-radius: 24px;
    padding: 2rem 2.4rem 2.6rem 2.4rem !important;
    box-shadow: 0 25px 70px rgba(0, 0, 0, 0.45);
    position: relative; z-index: 1;
    animation: fadeUp 0.6s ease;
}
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }

/* ---------- text colours inside the card ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stMarkdown p, .stMarkdown li,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] { color: #0f172a; }
[data-testid="stCaptionContainer"] { color: #475569; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1020 0%, #1e1b4b 100%); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] label div,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #e2e8f0 !important; }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 12px; font-weight: 600; border: 1px solid #e2e8f0; transition: all 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 8px 18px rgba(99, 102, 241, 0.35); border-color: #6366f1;
}
[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1, #06b6d4); border: none; color: white;
}

/* ---------- consistently visible controls and buttons ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button,
[data-testid="stFormSubmitButton"] > button {
    min-height: 44px !important; padding: 0.55rem 1rem !important;
    width: 100%; white-space: normal !important; line-height: 1.25 !important;
    color: #172554 !important; background: #eef2ff !important;
    border: 1.5px solid #818cf8 !important; font-size: 0.92rem !important;
    opacity: 1 !important; visibility: visible !important;
}
.stButton > button[kind="primary"], .stButton > button:focus-visible,
[data-testid="stBaseButton-primary"] {
    color: #ffffff !important; background: linear-gradient(90deg,#4f46e5,#0891b2) !important;
    border: 1px solid #4338ca !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled {
    color: #64748b !important; background: #e2e8f0 !important;
    border-color: #cbd5e1 !important; opacity: 0.85 !important;
}
.stButton > button p, .stDownloadButton > button p { color: inherit !important; }
.stButton > button:hover, .stDownloadButton > button:hover {
    color: #ffffff !important; background: #4338ca !important;
}
[data-testid="stSidebar"] .stButton > button { color: #ffffff !important; background: #3730a3 !important; border-color: #818cf8 !important; }
[data-testid="stSidebar"] .stButton > button:hover { background: #4f46e5 !important; }
[data-testid="stRadio"] label, [data-testid="stSelectbox"] label,
[data-testid="stCheckbox"] label, [data-testid="stToggle"] label { font-weight: 600 !important; }
[data-testid="stAlert"] { border-radius: 12px !important; }

/* ---------- metric cards ---------- */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #f1f5f9);
    border: 1px solid #e2e8f0; border-left: 5px solid #6366f1;
    padding: 14px 18px; border-radius: 14px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    transition: transform 0.2s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-3px); }

/* ---------- hero banner ---------- */
.hero {
    background: linear-gradient(120deg, #4f46e5, #0ea5e9, #14b8a6);
    background-size: 220% 220%; animation: bgShift 10s ease infinite;
    padding: 26px 32px; border-radius: 18px; margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(79, 70, 229, 0.35);
}
.stApp .hero h1 { color: white !important; margin: 0; font-weight: 800; letter-spacing: -0.5px; }
.stApp .hero p { color: rgba(255,255,255,0.92) !important; margin: 6px 0 0 0; }
.chip {
    display: inline-block; background: rgba(255,255,255,0.18); color: white;
    padding: 3px 12px; border-radius: 999px; font-size: 12px; margin: 10px 6px 0 0;
}
[data-testid="stExpander"] { border-radius: 12px; }
</style>
<div class="hero">
  <h1>📊 Data Analysis Studio</h1>
  <p>A complete workspace for analytics, feature engineering, machine learning and neural networks.</p>
  <span class="chip">pandas</span><span class="chip">Plotly</span><span class="chip">scikit-learn</span>
  <span class="chip">Neural Networks</span><span class="chip">AutoML</span><span class="chip">Explainability</span><span class="chip">created by @ahsanswati</span>
  <div style="margin-top:14px;color:white;font-size:14px">
    <a href="https://github.com/ahsanullahghani000-png/Data-Science-AI-projects" target="_blank"
       style="color:white;font-weight:700;margin-right:22px;text-decoration:none">GitHub Repository ↗</a>
    <a href="https://www.linkedin.com/in/ahsan-ghani-843434351/" target="_blank"
       style="color:white;font-weight:700;text-decoration:none">LinkedIn Profile ↗</a>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# GENERAL HELPERS
# =====================================================================
@st.cache_data
def load_seaborn_dataset(name):
    return sns.load_dataset(name)


@st.cache_data
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


def is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def dtype_group(series):
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "Numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Datetime"
    return "Text / Category"


def style_fig(fig, height=420):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0f172a"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def show(fig, height=420):
    st.plotly_chart(style_fig(fig, height), theme=None)


def null_report(df):
    """Table of only those columns that contain null values."""
    nulls = df.isnull().sum()
    report = pd.DataFrame(
        {
            "Column": nulls.index,
            "Null count": nulls.values,
            "Null %": (nulls.values / max(len(df), 1) * 100).round(2),
            "Data type": df.dtypes.astype(str).values,
        }
    )
    report = report[report["Null count"] > 0]
    return report.sort_values("Null count", ascending=False).reset_index(drop=True)


def impute_missing(df, numeric_strategy="median"):
    """Fill nulls automatically: numeric -> median/mean, others -> most frequent value."""
    out = df.copy()
    log = []
    for col in out.columns:
        n_null = int(out[col].isnull().sum())
        if n_null == 0:
            continue
        if is_numeric(out[col]):
            value = out[col].median() if numeric_strategy == "median" else out[col].mean()
            method = numeric_strategy
        else:
            mode = out[col].mode(dropna=True)
            if mode.empty:  # completely empty column, nothing to learn from
                continue
            value, method = mode.iloc[0], "most frequent"
        out[col] = out[col].fillna(value)
        log.append({"Column": col, "Filled": n_null, "Method": method, "Value used": str(value)})
    return out, pd.DataFrame(log)


# =====================================================================
# MODELING HELPERS
# =====================================================================
def detect_task(y):
    if is_numeric(y) and y.nunique() > 15:
        return "Regression"
    return "Classification"


def prepare_data(df, target, features, task):
    data = df[features + [target]].dropna(subset=[target])
    X = data[features].copy()
    y = data[target]
    for c in X.columns:
        if not is_numeric(X[c]):
            X[c] = X[c].astype(object)
    notes = []
    if task == "Classification":
        y = y.astype(str)
        counts = y.value_counts()
        rare = counts[counts < 5].index
        if len(rare) > 0:
            mask = ~y.isin(rare)
            notes.append(f"Removed {int((~mask).sum())} row(s) of very rare classes (fewer than 5 samples).")
            X, y = X[mask], y[mask]
    return X, y, notes


def build_preprocessor(X, config=None):
    """Build a leakage-safe preprocessing pipeline from the user's selections."""
    config = config or {}
    num = [c for c in X.columns if is_numeric(X[c])]
    cat = [c for c in X.columns if c not in num]

    numeric_steps = [("imp", SimpleImputer(strategy=config.get("num_impute", "median")))]
    scale_name = config.get("scaling", "StandardScaler")
    scaler = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
        "No scaling": "passthrough",
    }.get(scale_name, StandardScaler())
    numeric_steps.append(("scale", scaler))

    encoding = config.get("encoding", "One-Hot")
    encoder = (OneHotEncoder(handle_unknown="ignore", sparse_output=False)
               if encoding == "One-Hot"
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))

    transformers = []
    if num:
        transformers.append(("num", Pipeline(numeric_steps), num))
    if cat:
        cat_steps = [
            ("imp", SimpleImputer(strategy=config.get("cat_impute", "most_frequent"), fill_value="missing")),
            ("encode", encoder),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat))
    return ColumnTransformer(transformers, sparse_threshold=0)


def suggest_preprocessing(X):
    """Heuristic dataset-aware suggestions; user can override every setting."""
    numeric = [c for c in X.columns if is_numeric(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    outlier_columns = []
    for col in numeric:
        values = X[col].dropna()
        if len(values) > 4:
            q1, q3 = values.quantile([0.25, 0.75])
            spread = q3 - q1
            if spread > 0 and ((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).mean() > 0.05:
                outlier_columns.append(col)

    num_impute = "median" if outlier_columns else "mean"
    scaling = "RobustScaler" if outlier_columns else "StandardScaler"
    encoding = "One-Hot" if any(X[c].nunique(dropna=True) <= 20 for c in categorical) else "Ordinal"
    reasons = [
        f"Numeric missing values: {num_impute} imputation is a sensible starting point.",
        f"Scaling: {scaling} is suggested for neural networks and scale-sensitive models.",
        f"Categorical encoding: {encoding} encoding based on the category counts.",
    ]
    if outlier_columns:
        reasons.append("Possible outliers detected in: " + ", ".join(outlier_columns[:8]) + ".")
    if categorical:
        reasons.append(f"{len(categorical)} categorical feature(s) will be encoded.")
    return {
        "num_impute": num_impute,
        "cat_impute": "most_frequent",
        "scaling": scaling,
        "encoding": encoding,
        "drop_duplicates": False,
        "outlier_method": "Keep outliers",
        "outlier_iqr_factor": 1.5,
        "reasons": reasons,
    }


def preprocessing_controls(X, key_prefix):
    """AI recommendations plus fully manual preprocessing controls."""
    suggestion = suggest_preprocessing(X)
    st.markdown("### 🧹 Data preprocessing")
    with st.expander("AI preprocessing advisor — inspect recommendations", expanded=True):
        for reason in suggestion["reasons"]:
            st.write("• " + reason)
        use_ai = st.toggle("Use AI-suggested preprocessing", value=True, key=f"{key_prefix}_use_ai")
        if use_ai:
            config = {k: suggestion[k] for k in
                      ("num_impute", "cat_impute", "scaling", "encoding", "drop_duplicates")}
            st.success("AI preprocessing recommendations selected. You can switch to manual settings anytime.")
        else:
            c1, c2 = st.columns(2)
            config = {
                "num_impute": c1.selectbox(
                    "Numeric missing values", ["median", "mean", "most_frequent"],
                    index=["median", "mean", "most_frequent"].index(suggestion["num_impute"]),
                    key=f"{key_prefix}_num_imp"),
                "cat_impute": c2.selectbox(
                    "Categorical missing values", ["most_frequent", "constant"],
                    key=f"{key_prefix}_cat_imp"),
                "scaling": c1.selectbox(
                    "Feature scaling", ["StandardScaler", "MinMaxScaler", "RobustScaler", "No scaling"],
                    index=["StandardScaler", "MinMaxScaler", "RobustScaler", "No scaling"].index(suggestion["scaling"]),
                    key=f"{key_prefix}_scaling"),
                "encoding": c2.selectbox(
                    "Categorical encoding", ["One-Hot", "Ordinal"],
                    index=0 if suggestion["encoding"] == "One-Hot" else 1,
                    key=f"{key_prefix}_encoding"),
                "drop_duplicates": st.checkbox("Remove duplicate feature/target rows before training",
                                                key=f"{key_prefix}_duplicates"),
                "outlier_method": c1.selectbox(
                    "Outlier handling",
                    ["Keep outliers", "Remove outlier rows (IQR)", "Cap outliers (IQR)"],
                    key=f"{key_prefix}_outlier_method"),
                "outlier_iqr_factor": c2.select_slider(
                    "IQR sensitivity", options=[1.0, 1.5, 2.0, 3.0],
                    value=1.5, key=f"{key_prefix}_outlier_factor"),
            }
    if use_ai:
        config["outlier_method"] = "Keep outliers"
        config["outlier_iqr_factor"] = 1.5
    return config


def clean_training_rows(X, y, config):
    """Clean duplicate records and optionally remove/cap IQR outliers."""
    Xc, yc = X.copy(), y.copy()
    if not config:
        return Xc, yc
    if config.get("drop_duplicates"):
        combined = Xc.copy()
        combined["__target__"] = yc
        keep = ~combined.duplicated()
        Xc, yc = Xc.loc[keep], yc.loc[keep]

    method = config.get("outlier_method", "Keep outliers")
    numeric = [c for c in Xc.columns if is_numeric(Xc[c])]
    if method in ("Remove outlier rows (IQR)", "Cap outliers (IQR)") and numeric:
        factor = float(config.get("outlier_iqr_factor", 1.5))
        row_mask = pd.Series(False, index=Xc.index)
        bounds = {}
        for col in numeric:
            values = pd.to_numeric(Xc[col], errors="coerce")
            q1, q3 = values.quantile([0.25, 0.75])
            spread = q3 - q1
            if pd.notna(spread) and spread > 0:
                low, high = q1 - factor * spread, q3 + factor * spread
                bounds[col] = (low, high)
                row_mask |= (values < low) | (values > high)
        if method == "Remove outlier rows (IQR)":
            Xc, yc = Xc.loc[~row_mask], yc.loc[~row_mask]
        else:
            for col, (low, high) in bounds.items():
                Xc[col] = pd.to_numeric(Xc[col], errors="coerce").clip(low, high)
    return Xc, yc


def get_models(task):
    if task == "Classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1),
            "Support Vector Machine": SVC(probability=True, random_state=42),
            "Naive Bayes": GaussianNB(),
            "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Support Vector Machine": SVR(),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(),
    }


WHY = {
    "Logistic Regression": "It draws a simple, smooth decision boundary. It works best when classes are fairly separable and relationships are mostly linear, and it is fast and easy to explain.",
    "Linear Regression": "It fits a straight-line relationship between the features and the target. It works best when relationships are roughly linear, and it is fast and easy to interpret.",
    "Decision Tree": "It splits the data with simple if/else rules, so it is easy to read and can capture non-linear patterns, but a single tree can overfit.",
    "Extra Trees": "It trains many highly randomized trees and averages their predictions, often providing a strong tabular-data baseline.",
    "Support Vector Machine": "It learns a boundary with a margin; scaling is important and it can be slower on large datasets.",
    "Naive Bayes": "It uses Bayes’ theorem with a simplifying feature-independence assumption and is a fast classification baseline.",
    "Random Forest": "It averages many decision trees, so it handles non-linear patterns and mixed numeric/categorical features well and is robust against overfitting and outliers.",
    "Gradient Boosting": "It builds trees one after another, each fixing the mistakes of the previous one. It is often the most accurate model on table-style data and captures complex patterns.",
    "K-Nearest Neighbors": "It predicts from the most similar rows. It works well on small, clean, well-scaled data but gets weaker and slower with many rows or features.",
    "Neural Network": "It learns layers of weighted connections that combine the inputs into richer and richer patterns. It can capture very complex relationships, but needs more data and tuning and is harder to explain.",
}


def safe_split(X, y, test_size, stratify_ok, seed=42):
    try:
        return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y if stratify_ok else None)
    except ValueError:  # e.g. too few samples per class for stratifying
        return train_test_split(X, y, test_size=test_size, random_state=seed)


def recommend_models(X, y, task, max_rows=5000, pre_config=None):
    """Compare all candidate models with 3-fold cross-validation (on a sample if data is big)."""
    if len(X) > max_rows:
        idx = X.sample(max_rows, random_state=42).index
        Xs, ys = X.loc[idx], y.loc[idx]
    else:
        Xs, ys = X, y
    scoring = "accuracy" if task == "Classification" else "r2"
    rows, failed = [], []
    for name, model in get_models(task).items():
        pipe = Pipeline([("pre", build_preprocessor(Xs, pre_config)), ("model", model)])
        try:
            scores = cross_val_score(pipe, Xs, ys, cv=3, scoring=scoring)
            rows.append({"Model": name, "CV score": float(scores.mean()), "Std": float(scores.std())})
        except Exception as e:  # keep going if one model fails
            failed.append(f"{name}: {e}")
    table = pd.DataFrame(rows, columns=["Model", "CV score", "Std"])
    table = table.sort_values("CV score", ascending=False).reset_index(drop=True)
    return table, failed, len(Xs)


def explain_choice(table, task, n_rows, n_cat):
    best = table.iloc[0]
    metric = "accuracy" if task == "Classification" else "R²"
    text = f"**{best['Model']}** gave the best cross-validated {metric} ({best['CV score']:.3f}). {WHY[best['Model']]}"
    if len(table) > 1:
        second = table.iloc[1]
        gap = best["CV score"] - second["CV score"]
        if gap < 0.01:
            text += f" It is very close to **{second['Model']}** ({second['CV score']:.3f}), so either would be a reasonable choice."
        else:
            text += f" It beat the runner-up, **{second['Model']}** ({second['CV score']:.3f}), by {gap:.3f}."
    if n_rows < 1000:
        text += " Your dataset is small, so scores can vary a bit from run to run."
    if n_cat > 0:
        text += f" Your data has {n_cat} categorical column(s); they were one-hot encoded automatically."
    return text


def permutation_importance_manual(predict_fn, X_te, y_te, task, n_repeats=3, max_rows=800, seed=42):
    """How much does the score drop when one input column is shuffled? Bigger drop = more important."""
    rng = np.random.default_rng(seed)
    if len(X_te) > max_rows:
        idx = rng.choice(len(X_te), size=max_rows, replace=False)
        Xs, ys = X_te.iloc[idx], y_te.iloc[idx]
    else:
        Xs, ys = X_te, y_te

    def score(Xv):
        pred = predict_fn(Xv)
        return accuracy_score(ys, pred) if task == "Classification" else r2_score(ys, pred)

    base = score(Xs)
    rows = []
    for c in Xs.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = Xs.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            drops.append(base - score(Xp))
        rows.append({"Feature": c, "Importance": float(np.mean(drops))})
    return pd.DataFrame(rows).sort_values("Importance", ascending=False).reset_index(drop=True)


def make_schema(X):
    """Remember each input column so we can build a prediction form later."""
    schema = {}
    for c in X.columns:
        if is_numeric(X[c]):
            s = X[c].dropna()
            schema[c] = {"type": "num", "default": float(s.median()) if len(s) else 0.0}
        else:
            vals = sorted(X[c].dropna().unique().tolist(), key=lambda v: str(v))
            mode = X[c].mode(dropna=True)
            schema[c] = {
                "type": "cat",
                "options": vals[:100],
                "many": len(vals) > 100,
                "default": mode.iloc[0] if len(mode) else "",
            }
    return schema


def build_result(kind, task, model_name, target, X_tr, X_te, y_tr, y_te, train_pred, pred, predict_fn):
    res = {"kind": kind, "task": task, "model": model_name, "target": target,
           "n_train": len(X_tr), "n_test": len(X_te), "X_test_raw": X_te.copy()}
    if task == "Classification":
        labels = sorted(pd.concat([y_tr, y_te]).unique().tolist())
        res["metrics"] = {
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1 score": f1_score(y_te, pred, average="weighted", zero_division=0),
        }
        res["train_score"] = accuracy_score(y_tr, train_pred)
        res["test_score"] = res["metrics"]["Accuracy"]
        res["labels"] = labels
        res["cm"] = confusion_matrix(y_te, pred, labels=labels)
        res["report"] = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T
    else:
        res["metrics"] = {
            "R² score": r2_score(y_te, pred),
            "MAE": mean_absolute_error(y_te, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        }
        res["train_score"] = r2_score(y_tr, train_pred)
        res["test_score"] = res["metrics"]["R² score"]
        res["y_true"], res["y_pred"] = np.asarray(y_te), np.asarray(pred)
    res["importance"] = permutation_importance_manual(predict_fn, X_te, y_te, task)
    res["schema"] = make_schema(X_tr)
    return res


def train_and_evaluate(X, y, task, model_name, test_size, pre_config=None):
    ok = task == "Classification" and y.value_counts().min() >= 2
    X_tr, X_te, y_tr, y_te = safe_split(X, y, test_size, ok)
    pipe = Pipeline([("pre", build_preprocessor(X_tr, pre_config)), ("model", get_models(task)[model_name])])
    pipe.fit(X_tr, y_tr)
    res = build_result("sk", task, model_name, y.name, X_tr, X_te, y_tr, y_te,
                       pipe.predict(X_tr), pipe.predict(X_te), pipe.predict)
    res["pipe"] = pipe
    return res


def result_comment(res):
    score = res["test_score"]
    name = "accuracy" if res["task"] == "Classification" else "R²"
    if score >= 0.9:
        level = "excellent"
    elif score >= 0.75:
        level = "good"
    elif score >= 0.55:
        level = "moderate"
    else:
        level = "weak"
    text = f"On unseen test data the model's {name} is **{score:.3f}**, which is **{level}**."
    gap = res["train_score"] - score
    if gap > 0.10:
        text += (
            f" The training {name} ({res['train_score']:.3f}) is much higher than the test {name}, "
            "so the model is **overfitting**. Try a simpler model, remove noisy columns, or use more data."
        )
    else:
        text += f" The training {name} ({res['train_score']:.3f}) is close to the test {name}, so the model generalises well."
    if level == "weak":
        text += " Try other features, a different model, or check for data quality problems."
    return text


def predict_row(res, row):
    """Predict one row. Returns (prediction, dict of class probabilities or None)."""
    proba = None
    if res["kind"] == "sk":
        pipe = res["pipe"]
        pred = pipe.predict(row)[0]
        if res["task"] == "Classification" and hasattr(pipe, "predict_proba"):
            classes = pipe.named_steps["model"].classes_
            proba = dict(zip(classes, pipe.predict_proba(row)[0]))
    else:
        Xt = res["pre"].transform(row)
        net = res["net"]
        if res["task"] == "Classification":
            pred = net.predict(Xt)[0]
            proba = dict(zip(net.classes_, net.predict_proba(Xt)[0]))
        else:
            pred = res["ysc"].inverse_transform(np.asarray(net.predict(Xt)).reshape(-1, 1)).ravel()[0]
    return pred, proba


def prediction_form(res, key):
    st.markdown("#### 🔮 Try the model: enter values and get a prediction")
    with st.form(f"pred_form_{key}"):
        cols = st.columns(3)
        values = {}
        for i, (c, info) in enumerate(res["schema"].items()):
            with cols[i % 3]:
                if info["type"] == "num":
                    values[c] = st.number_input(c, value=float(info["default"]))
                elif info["many"] or not info["options"]:
                    values[c] = st.text_input(c, value=str(info["default"]))
                else:
                    opts = info["options"]
                    try:
                        idx = opts.index(info["default"])
                    except ValueError:
                        idx = 0
                    values[c] = st.selectbox(c, opts, index=idx)
        submitted = st.form_submit_button("🔮 Predict", type="primary")
    if submitted:
        row = pd.DataFrame([values])
        for c, info in res["schema"].items():
            if info["type"] == "cat":
                row[c] = row[c].astype(object)
        pred, proba = predict_row(res, row)
        if res["task"] == "Classification":
            st.success(f"Predicted **{res['target']}** = **{pred}**")
            if proba:
                pdf = pd.DataFrame({"Class": [str(k) for k in proba], "Probability": list(proba.values())})
                fig = px.bar(pdf.sort_values("Probability"), x="Probability", y="Class", orientation="h",
                             text=pdf.sort_values("Probability")["Probability"].round(3))
                fig.update_layout(title="Class probabilities")
                show(fig, 300)
        else:
            st.success(f"Predicted **{res['target']}** = **{pred:,.3f}**")


def model_download(res, key):
    state_key = f"model_bytes_{key}"
    if st.button("📦 Prepare trained model for download", key=f"prep_{key}"):
        if res["kind"] == "sk":
            payload = {"pipeline": res["pipe"], "target": res["target"], "features": list(res["schema"])}
        else:
            payload = {"preprocessor": res["pre"], "network": res["net"], "y_scaler": res["ysc"],
                       "target": res["target"], "features": list(res["schema"])}
        st.session_state[state_key] = pickle.dumps(payload)
    if st.session_state.get(state_key):
        st.download_button(
            "⬇️ Download trained model (.pkl)",
            data=st.session_state[state_key],
            file_name=f"{res['model'].replace(' ', '_').lower()}.pkl",
            key=f"dl_{key}",
        )
        st.caption("Load it later with pickle.load(open('model.pkl','rb')) and call .predict() on a DataFrame.")


def show_result(res):
    st.subheader(f"Result: {res['model']} ({res['task']})")
    cols = st.columns(len(res["metrics"]))
    for col, (k, v) in zip(cols, res["metrics"].items()):
        col.metric(k, f"{v:.3f}")
    st.info(result_comment(res))
    st.caption(f"Trained on {res['n_train']:,} rows, tested on {res['n_test']:,} rows.")

    if res.get("net_fig") is not None:
        st.markdown("#### 🧠 The trained neural network")
        st.caption("Cyan lines = positive weights, pink lines = negative weights, thicker = stronger. "
                   "Brighter neurons are more active.")
        st.plotly_chart(res["net_fig"], theme=None)
        st.plotly_chart(res["curve_fig"], theme=None)

    left, right = st.columns(2)
    if res["task"] == "Classification":
        with left:
            fig = px.imshow(res["cm"], x=res["labels"], y=res["labels"], text_auto=True,
                            color_continuous_scale="Blues", aspect="auto",
                            labels=dict(x="Predicted", y="Actual", color="Count"))
            fig.update_layout(title="Confusion matrix")
            show(fig, 400)
        with right:
            st.markdown("**Classification report**")
            st.dataframe(res["report"].round(3))
    else:
        yt, yp = res["y_true"], res["y_pred"]
        if len(yt) > 3000:
            sel = np.random.default_rng(0).choice(len(yt), 3000, replace=False)
            yt, yp = yt[sel], yp[sel]
        with left:
            lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=yt, y=yp, mode="markers", name="Predictions",
                                     marker=dict(color="#6366f1", opacity=0.55)))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect",
                                     line=dict(color="#ef4444", dash="dash")))
            fig.update_layout(title="Actual vs predicted", xaxis_title="Actual", yaxis_title="Predicted")
            show(fig, 400)
        with right:
            fig = px.histogram(x=yt - yp, nbins=40, labels={"x": "Error (actual - predicted)"})
            fig.update_layout(title="Error distribution", showlegend=False)
            show(fig, 400)

    imp = res["importance"].sort_values("Importance")
    metric_name = "accuracy" if res["task"] == "Classification" else "R²"
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale=["#c7d2fe", "#6366f1", "#4338ca"])
    fig.update_layout(title=f"Feature importance (drop in {metric_name} when the column is shuffled)")
    fig.update_coloraxes(showscale=False)
    show(fig, max(300, 28 * len(imp) + 120))


# =====================================================================
# NEURAL NETWORK ANIMATION HELPERS
# =====================================================================
def activation_fn(name):
    return {
        "relu": lambda z: np.maximum(z, 0),
        "tanh": np.tanh,
        "logistic": lambda z: 1 / (1 + np.exp(-z)),
        "identity": lambda z: z,
    }[name]


def layer_activations(net, Xs, act_name):
    """Average absolute activation of every neuron on a small sample (drives the node glow)."""
    f = activation_fn(act_name)
    a = Xs
    acts = [np.abs(a).mean(axis=0)]
    last = len(net.coefs_) - 1
    for i, (W, b) in enumerate(zip(net.coefs_, net.intercepts_)):
        z = a @ W + b
        a = f(z) if i < last else z
        acts.append(np.abs(a).mean(axis=0))
    return acts


def network_figure(net, Xs, act_name, epoch, total, max_nodes=8):
    coefs = net.coefs_
    sizes = [coefs[0].shape[0]] + [c.shape[1] for c in coefs]
    n_layers = len(sizes)
    acts = layer_activations(net, Xs, act_name)
    shown = [np.unique(np.linspace(0, s - 1, min(s, max_nodes)).round().astype(int)) for s in sizes]

    pos = []
    for li, idx in enumerate(shown):
        n = len(idx)
        pos.append((np.full(n, float(li)), (np.arange(n) - (n - 1) / 2.0) * -1.0))

    # edges, grouped by sign and strength so we only need a few traces
    groups = {}
    for li, W in enumerate(coefs):
        sub = W[np.ix_(shown[li], shown[li + 1])]
        m = float(np.abs(sub).max()) or 1.0
        for a_i in range(sub.shape[0]):
            for b_i in range(sub.shape[1]):
                w = sub[a_i, b_i]
                strength = abs(w) / m
                level = 0 if strength < 0.33 else (1 if strength < 0.66 else 2)
                xs, ys = groups.setdefault((bool(w >= 0), level), ([], []))
                xs.extend([pos[li][0][a_i], pos[li + 1][0][b_i], None])
                ys.extend([pos[li][1][a_i], pos[li + 1][1][b_i], None])

    fig = go.Figure()
    for (positive, level), (xs, ys) in groups.items():
        alpha = [0.20, 0.45, 0.85][level]
        width = [0.7, 1.6, 2.8][level]
        rgb = "34,211,238" if positive else "251,113,133"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=f"rgba({rgb},{alpha})", width=width)))

    for li, idx in enumerate(shown):
        a = np.asarray(acts[li])[idx]
        norm = a / (float(a.max()) or 1.0)
        fig.add_trace(go.Scatter(
            x=pos[li][0], y=pos[li][1], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=19, color=norm, cmin=0, cmax=1,
                        colorscale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#fde047"]],
                        line=dict(color="white", width=1.5)),
        ))

    names = ["Input"] + [f"Hidden {i}" for i in range(1, n_layers - 1)] + ["Output"]
    top = max(float(p[1].max()) for p in pos)
    for li in range(n_layers):
        extra = f" (showing {len(shown[li])})" if sizes[li] > len(shown[li]) else ""
        fig.add_annotation(x=li, y=top + 1.0, showarrow=False, font=dict(color="#cbd5e1", size=12),
                           text=f"<b>{names[li]}</b><br>{sizes[li]} neurons{extra}")

    fig.update_layout(
        height=400, paper_bgcolor="#0b1020", plot_bgcolor="#0b1020", showlegend=False, transition=dict(duration=350, easing="cubic-in-out"),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(visible=False, range=[-0.6, n_layers - 0.4]),
        yaxis=dict(visible=False, range=[-(max_nodes / 2.0) - 0.8, (max_nodes / 2.0) + 1.8]),
        title=dict(text=f"Neural network · epoch {epoch}/{total}", font=dict(color="#e2e8f0", size=15), x=0.02),
    )
    return fig


def training_curves(hist, task):
    val_name = "Validation accuracy" if task == "Classification" else "Validation R²"
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Training loss", val_name))
    fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["loss"], mode="lines+markers", name="loss",
                             line=dict(color="#6366f1", width=3, shape="spline", smoothing=1.0)), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["val"], mode="lines+markers", name="validation",
                             line=dict(color="#10b981", width=3, shape="spline", smoothing=1.0)), row=1, col=2)
    fig.update_xaxes(title_text="Epoch")
    fig.update_layout(showlegend=False)
    return style_fig(fig, 320)


def dl_predict(pre, net, ysc, task, Xdf):
    p = net.predict(pre.transform(Xdf))
    if task == "Regression":
        p = ysc.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
    return p


def quick_tune_neural_network(X, y, task, pre_config, suggested_layers, suggested_lr):
    """Compare a small, practical MLP search space using cross-validation."""
    from sklearn.model_selection import StratifiedKFold, KFold

    if len(X) > 2500:
        sample_idx = X.sample(2500, random_state=42).index
        X_search, y_search = X.loc[sample_idx], y.loc[sample_idx]
    else:
        X_search, y_search = X, y

    candidates = [
        {"layers": suggested_layers, "activation": "relu", "lr": suggested_lr, "alpha": 0.0001},
        {"layers": suggested_layers, "activation": "tanh", "lr": suggested_lr, "alpha": 0.0001},
        {"layers": suggested_layers, "activation": "relu", "lr": 0.001, "alpha": 0.001},
        {"layers": (suggested_layers[0],), "activation": "relu", "lr": suggested_lr, "alpha": 0.001},
    ]
    if task == "Classification":
        min_class = int(y_search.value_counts().min())
        folds = min(3, min_class)
        if folds < 2:
            raise ValueError("Each class needs at least two rows for cross-validation.")
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        scoring = "accuracy"
    else:
        cv = KFold(n_splits=3, shuffle=True, random_state=42)
        scoring = "r2"

    rows = []
    for params in candidates:
        if task == "Classification":
            model = MLPClassifier(hidden_layer_sizes=params["layers"], activation=params["activation"],
                                  solver="adam", learning_rate_init=params["lr"], alpha=params["alpha"],
                                  max_iter=120, random_state=42, early_stopping=True)
        else:
            model = MLPRegressor(hidden_layer_sizes=params["layers"], activation=params["activation"],
                                 solver="adam", learning_rate_init=params["lr"], alpha=params["alpha"],
                                 max_iter=120, random_state=42, early_stopping=True)
        pipe = Pipeline([("pre", build_preprocessor(X_search, pre_config)), ("model", model)])
        scores = cross_val_score(pipe, X_search, y_search, cv=cv, scoring=scoring, error_score="raise")
        rows.append({**params, "CV score": float(np.mean(scores)), "CV std": float(np.std(scores))})

    result = pd.DataFrame(rows).sort_values("CV score", ascending=False).reset_index(drop=True)
    return result, len(X_search)


def automl_search_and_evaluate(X, y, task, model_name, test_size, pre_config=None, n_iter=8):
    """Tune a selected estimator on training folds only, then evaluate once on held-out data."""
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import randint, loguniform

    ok = task == "Classification" and y.value_counts().min() >= 2
    X_tr, X_te, y_tr, y_te = safe_split(X, y, test_size, ok)
    estimator = get_models(task)[model_name]
    grids = {
        "Random Forest": {"model__n_estimators": [100, 160, 240], "model__max_depth": [None, 8, 16, 24], "model__min_samples_split": [2, 4, 8]},
        "Extra Trees": {"model__n_estimators": [100, 160, 240], "model__max_depth": [None, 8, 16, 24], "model__min_samples_split": [2, 4, 8]},
        "Decision Tree": {"model__max_depth": [None, 3, 5, 8, 12, 20], "model__min_samples_split": [2, 4, 8, 12], "model__min_samples_leaf": [1, 2, 4]},
        "K-Nearest Neighbors": {"model__n_neighbors": [3, 5, 7, 9, 13, 17], "model__weights": ["uniform", "distance"], "model__p": [1, 2]},
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 5, 10, 30]},
        "Support Vector Machine": {"model__C": [0.1, 1, 5, 10, 20], "model__gamma": ["scale", "auto"], "model__kernel": ["rbf", "linear"]},
        "Gradient Boosting": {"model__max_iter": [80, 120, 180, 240], "model__learning_rate": [0.03, 0.06, 0.1, 0.15], "model__max_leaf_nodes": [7, 15, 31]},
    }
    if model_name not in grids:
        raise ValueError(f"Advanced tuning is not configured for {model_name}. Try Random Forest, Extra Trees, Decision Tree, KNN, Logistic Regression, SVM or Gradient Boosting.")
    min_class = int(y_tr.value_counts().min()) if task == "Classification" else 3
    folds = min(3, min_class) if task == "Classification" else 3
    if folds < 2:
        raise ValueError("Each class needs at least two training examples for tuning.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42) if task == "Classification" else KFold(n_splits=3, shuffle=True, random_state=42)
    scoring = "accuracy" if task == "Classification" else "r2"
    pipe = Pipeline([("pre", build_preprocessor(X_tr, pre_config)), ("model", estimator)])
    search = RandomizedSearchCV(pipe, grids[model_name], n_iter=min(n_iter, 10), scoring=scoring, cv=cv,
                                random_state=42, n_jobs=-1, refit=True, error_score="raise")
    search.fit(X_tr, y_tr)
    best = search.best_estimator_
    result = build_result("sk", task, f"{model_name} (AutoML tuned)", y.name, X_tr, X_te, y_tr, y_te,
                          best.predict(X_tr), best.predict(X_te), best.predict)
    result["pipe"] = best
    result["best_params"] = search.best_params_
    result["cv_score"] = float(search.best_score_)
    result["cv_results"] = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(10)
    return result


def create_pdf_report(df, res=None):
    """Create a compact PDF dataset/model report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#475569")))
    story = [Paragraph("Data Analysis Studio — Analysis Report", styles["Title"]),
             Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["SmallNote"]), Spacer(1, 8*mm)]
    missing = int(df.isna().sum().sum())
    overview = [["Dataset metric", "Value"], ["Rows", f"{len(df):,}"], ["Columns", f"{df.shape[1]:,}"],
                ["Missing cells", f"{missing:,}"], ["Duplicate rows", f"{int(df.duplicated().sum()):,}"],
                ["Completeness", f"{100*(1-missing/max(df.size,1)):.2f}%"]]
    t = Table(overview, colWidths=[75*mm, 75*mm]); t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0),colors.HexColor("#312e81")), ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f9")]),
        ("PADDING",(0,0),(-1,-1),7)])); story += [Paragraph("Dataset overview", styles["Heading2"]), t, Spacer(1,6*mm)]
    profile_rows = [["Column", "Type", "Missing", "Unique"]]
    for col in df.columns[:35]: profile_rows.append([str(col)[:32], str(df[col].dtype), str(int(df[col].isna().sum())), str(int(df[col].nunique(dropna=True)))])
    pt = Table(profile_rows, repeatRows=1, colWidths=[62*mm,35*mm,25*mm,28*mm]); pt.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0e7490")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#cbd5e1")),("FONTSIZE",(0,0),(-1,-1),8),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8fafc")]),("PADDING",(0,0),(-1,-1),5)]))
    story += [Paragraph("Column profile (first 35 columns)", styles["Heading2"]), pt]
    if res:
        story += [Spacer(1,7*mm), Paragraph("Model evaluation", styles["Heading2"]),
                  Paragraph(f"Model: {res['model']} | Task: {res['task']} | Target: {res['target']}", styles["BodyText"]), Spacer(1,3*mm)]
        metrics = [["Metric", "Value"]] + [[str(k), f"{float(v):.5f}"] for k,v in res.get("metrics",{}).items()]
        metrics += [["Training score", f"{float(res.get('train_score',0)):.5f}"], ["Test score", f"{float(res.get('test_score',0)):.5f}"]]
        mt = Table(metrics, colWidths=[75*mm,75*mm]); mt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#312e81")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")),("PADDING",(0,0),(-1,-1),6)]))
        story += [mt, Spacer(1,5*mm), Paragraph("Feature importance is a model diagnostic and does not establish causation.", styles["SmallNote"])]
    story.append(Spacer(1,5*mm)); story.append(Paragraph("Note: model scores are estimates on a held-out test split and do not guarantee future performance.", styles["SmallNote"]))
    doc.build(story)
    return buf.getvalue()


def parse_layers(txt):
    try:
        layers = [int(x) for x in txt.replace(" ", "").split(",") if x]
    except ValueError:
        return None
    if not layers or len(layers) > 4 or any(n < 1 or n > 512 for n in layers):
        return None
    return tuple(layers)


def train_deep_learning(X, y, task, test_size, layers, activation, lr, epochs, batch, animate, delay, ui, pre_config=None, alpha=0.0001, update_every=2):
    ok = task == "Classification" and y.value_counts().min() >= 2
    X_tr, X_te, y_tr, y_te = safe_split(X, y, test_size, ok)
    ok2 = task == "Classification" and y_tr.value_counts().min() >= 2
    X_fit, X_val, y_fit, y_val = safe_split(X_tr, y_tr, 0.1, ok2, seed=1)

    pre = build_preprocessor(X_fit, pre_config)
    Xf = pre.fit_transform(X_fit)
    Xv = pre.transform(X_val)

    ysc = None
    if task == "Classification":
        net = MLPClassifier(hidden_layer_sizes=layers, activation=activation, solver="adam",
                            learning_rate_init=lr, batch_size=batch, alpha=alpha, random_state=42)
        classes = np.unique(y_fit.values)
        yf, yv = y_fit.values, y_val.values
    else:
        net = MLPRegressor(hidden_layer_sizes=layers, activation=activation, solver="adam",
                           learning_rate_init=lr, batch_size=batch, alpha=alpha, random_state=42)
        ysc = StandardScaler().fit(y_fit.values.reshape(-1, 1).astype(float))
        yf = ysc.transform(y_fit.values.reshape(-1, 1).astype(float)).ravel()
        yv = ysc.transform(y_val.values.reshape(-1, 1).astype(float)).ravel()

    rng = np.random.default_rng(0)
    Xs = Xf[rng.choice(len(Xf), size=min(64, len(Xf)), replace=False)]
    hist = {"epoch": [], "loss": [], "val": []}
    val_name = "val accuracy" if task == "Classification" else "val R²"
    run_id = int(time.time() * 1000)

    for epoch in range(1, epochs + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task == "Classification" and epoch == 1:
                net.partial_fit(Xf, yf, classes=classes)
            else:
                net.partial_fit(Xf, yf)
        pred_v = net.predict(Xv)
        val = accuracy_score(yv, pred_v) if task == "Classification" else r2_score(yv, pred_v)
        hist["epoch"].append(epoch)
        hist["loss"].append(float(net.loss_))
        hist["val"].append(float(val))

        ui["bar"].progress(epoch / epochs)
        ui["status"].markdown(f"**Epoch {epoch}/{epochs}** &nbsp;·&nbsp; loss `{net.loss_:.4f}` &nbsp;·&nbsp; {val_name} `{val:.3f}`")
        if (animate and epoch % update_every == 0) or epoch == 1 or epoch == epochs:
            ui["net"].plotly_chart(network_figure(net, Xs, activation, epoch, epochs),
                                   theme=None, key=f"net_{run_id}_{epoch}")
            ui["curve"].plotly_chart(training_curves(hist, task), theme=None, key=f"curve_{run_id}_{epoch}")
            if delay > 0:
                time.sleep(delay)

    predict_fn = lambda Xdf: dl_predict(pre, net, ysc, task, Xdf)
    res = build_result("dl", task, "Neural Network", y.name, X_tr, X_te, y_tr, y_te,
                       predict_fn(X_tr), predict_fn(X_te), predict_fn)
    res.update({
        "pre": pre, "net": net, "ysc": ysc, "layers": layers, "activation": activation,
        "net_fig": network_figure(net, Xs, activation, epochs, epochs),
        "curve_fig": training_curves(hist, task),
    })
    return res


# =====================================================================
# SHARED "WHAT DO YOU WANT TO PREDICT" PANEL
# =====================================================================
def problem_setup(df):
    all_cols = df.columns.tolist()
    c1, c2 = st.columns(2)
    target = c1.selectbox("🎯 Target column (what to predict)", all_cols, index=len(all_cols) - 1)
    other_cols = [c for c in all_cols if c != target]
    features = c2.multiselect("🧩 Feature columns (inputs)", other_cols, default=other_cols)

    if not features:
        st.warning("Select at least one feature column.")
        st.stop()

    auto_task = detect_task(df[target])
    c3, c4 = st.columns(2)
    task = c3.selectbox(
        "Problem type", ["Classification", "Regression"],
        index=0 if auto_task == "Classification" else 1,
        help=f"Auto-detected as {auto_task}. Change it only if you know better.",
    )
    test_size = c4.slider("Test data size", 0.1, 0.4, 0.2, 0.05)

    if task == "Regression" and not is_numeric(df[target]):
        st.error("Regression needs a numeric target column. Choose another target or switch to Classification.")
        st.stop()
    if task == "Classification" and df[target].nunique() > 50:
        st.warning("This target has more than 50 different values. Classification may be slow and poor; "
                   "consider Regression or another target.")

    st.caption("⚠️ Do not keep columns that already reveal the answer (for example 'alive' when predicting "
               "'survived'), otherwise the score will look unrealistically perfect.")

    X, y, notes = prepare_data(df, target, features, task)
    for n in notes:
        st.info(n)
    if len(X) < 30:
        st.error("Not enough rows to train a model.")
        st.stop()
    return target, features, task, test_size, X, y


# =====================================================================
# SIDEBAR: DATA SOURCE
# =====================================================================
RESET_KEYS = ("rec", "result", "dl_result", "dl_tuning", "automl_result", "impute_log", "show_summary", "model_bytes_sk", "model_bytes_dl")

with st.sidebar:
    st.header("📁 Data Source")
    source = st.radio("Choose source", ["Built-in dataset", "Upload CSV"])

    if source == "Built-in dataset":
        name = st.selectbox("Select a dataset", ["iris", "titanic", "tips", "diamonds"])
        original = load_seaborn_dataset(name)
        src_key = f"builtin:{name}"
    else:
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file is None:
            st.info("Upload a CSV file to start.")
            st.stop()
        original = load_csv(uploaded_file.getvalue())
        src_key = f"csv:{uploaded_file.name}:{uploaded_file.size}"

# new data source chosen -> reset everything
if st.session_state.get("src_key") != src_key:
    st.session_state.src_key = src_key
    st.session_state.original = original
    st.session_state.df = original.copy()
    for k in RESET_KEYS:
        st.session_state.pop(k, None)

df = st.session_state.df

with st.sidebar:
    st.divider()
    st.caption(f"Current data: {df.shape[0]:,} rows × {df.shape[1]} columns")
    st.caption(f"Null cells: {int(df.isnull().sum().sum()):,}")
    if st.button("↩️ Reset to original data"):
        st.session_state.df = st.session_state.original.copy()
        for k in RESET_KEYS:
            st.session_state.pop(k, None)
        st.rerun()

# =====================================================================
# NAVIGATION
# =====================================================================
PAGES = ["🏠 Smart Dashboard", "📄 Overview", "🔬 Advanced EDA", "❓ Null Values", "📈 Summary", "🧹 Impute", "🛠️ Feature Engineering", "🎨 Charts", "🤖 Modeling", "🧠 Deep Learning", "🔍 Explainability", "📦 Reports & Export"]
if st.session_state.get("page") not in PAGES:
    st.session_state.page = PAGES[0]
with st.sidebar:
    st.divider()
    st.markdown("### 🧭 Workspace")
    st.session_state.page = st.radio("Navigate", PAGES, index=PAGES.index(st.session_state.page), label_visibility="collapsed")
st.divider()
page = st.session_state.page

# =====================================================================
# PAGE: SMART DASHBOARD
# =====================================================================
if page == "🏠 Smart Dashboard":
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    dupes = int(df.duplicated().sum())
    numeric = [c for c in df.columns if is_numeric(df[c])]
    categorical = [c for c in df.columns if c not in numeric]
    completeness = 100 * (1 - missing / max(df.size, 1))
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))

    st.markdown("""
    <style>
    /* Premium midnight dashboard palette: navy + teal + soft cyan */
    .block-container:has(.studio-dashboard){
      max-width:1500px!important;
      background:linear-gradient(145deg,#07111f 0%,#091827 55%,#0b2028 100%)!important;
      border:1px solid #1b4250;border-radius:20px!important;
      padding:1.5rem 1.7rem 2rem!important;
      box-shadow:0 18px 55px rgba(0,0,0,.42)!important
    }
    .studio-dashboard,.studio-dashboard *{color:#f3f8ff!important}
    .studio-dashboard .dash-title{font-size:1.65rem;font-weight:850;letter-spacing:.02em;color:#f8fbff!important}
    .studio-dashboard .dash-sub{color:#b7c9d9!important;font-size:.9rem;margin-top:.2rem}
    .block-container:has(.studio-dashboard) h1,
    .block-container:has(.studio-dashboard) h2,
    .block-container:has(.studio-dashboard) h3,
    .block-container:has(.studio-dashboard) h4,
    .block-container:has(.studio-dashboard) p,
    .block-container:has(.studio-dashboard) label,
    .block-container:has(.studio-dashboard) [data-testid="stCaptionContainer"],
    .block-container:has(.studio-dashboard) [data-testid="stMarkdownContainer"],
    .block-container:has(.studio-dashboard) [data-testid="stAlert"] *{color:#f3f8ff!important}

    /* Plotly chart titles, axes, legends and labels */
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .xtick text,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .ytick text,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .gtitle,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .legendtext,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .infolayer text,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .pie text,
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"] .annotation-text{fill:#f3f8ff!important}

    .studio-dashboard .dash-kpi{
      background:linear-gradient(145deg,#10243a,#103541);
      border:1px solid #24566a;border-radius:15px;padding:16px 17px;min-height:108px;
      box-shadow:0 8px 24px rgba(0,0,0,.24);transition:all .2s ease
    }
    .studio-dashboard .dash-kpi:hover{border-color:#27c6c1;transform:translateY(-2px)}
    .studio-dashboard .kpi-label{color:#8edbd7!important;font-size:.72rem;font-weight:800;letter-spacing:.05em}
    .studio-dashboard .kpi-value{color:#ffffff!important;font-size:1.6rem;font-weight:850;margin-top:8px}
    .studio-dashboard .kpi-note{color:#a8c0d0!important;font-size:.72rem;margin-top:6px}
    .studio-dashboard .panel-label{
      color:#dff8ff!important;font-size:.78rem;font-weight:800;letter-spacing:.09em;
      border-bottom:1px solid #24566a;padding:8px 2px;margin:10px 0 4px
    }

    /* Fix the low-contrast pale buttons shown in the screenshot */
    .block-container:has(.studio-dashboard) [data-testid="stButton"]>button{
      background:linear-gradient(135deg,#087f8c,#0e7490)!important;
      color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;
      border:1px solid #31c6c2!important;border-radius:11px!important;
      min-height:43px;font-weight:750!important;letter-spacing:.01em;
      box-shadow:0 5px 15px rgba(0,190,190,.13)!important;
      transition:all .18s ease!important
    }
    .block-container:has(.studio-dashboard) [data-testid="stButton"]>button p,
    .block-container:has(.studio-dashboard) [data-testid="stButton"]>button span{
      color:#ffffff!important;-webkit-text-fill-color:#ffffff!important
    }
    .block-container:has(.studio-dashboard) [data-testid="stButton"]>button:hover{
      background:linear-gradient(135deg,#0e9b9b,#087eaa)!important;
      border-color:#74f0e6!important;box-shadow:0 7px 20px rgba(0,210,200,.24)!important;
      transform:translateY(-1px)
    }
    .block-container:has(.studio-dashboard) [data-testid="stButton"]>button:focus{
      outline:2px solid #67e8df!important;outline-offset:2px
    }
    .block-container:has(.studio-dashboard) a{color:#65c9ff!important}
    .block-container:has(.studio-dashboard) hr{border-color:#285064!important}
    .block-container:has(.studio-dashboard) [data-testid="stPlotlyChart"]{
      border:1px solid #1d4658;border-radius:14px;padding:6px;
      background:linear-gradient(145deg,#0a1928,#0b2029)
    }
    </style>
    <div class="studio-dashboard">
      <div class="dash-title">DATA ANALYTICS / OVERVIEW</div>
      <div class="dash-sub">Live dataset intelligence · Data quality · Feature behaviour · Model readiness</div>
    </div>
    """, unsafe_allow_html=True)

    kpis = [
        ("TOTAL ROWS", f"{rows:,}", "Records in current dataset"),
        ("FEATURES", f"{cols:,}", f"{len(numeric)} numeric · {len(categorical)} categorical"),
        ("COMPLETENESS", f"{completeness:.1f}%", "Non-missing cells"),
        ("MISSING CELLS", f"{missing:,}", "Values requiring attention"),
        ("DUPLICATES", f"{dupes:,}", "Exact duplicate records"),
        ("MEMORY", f"{memory_mb:.2f} MB", "Approximate dataframe size"),
    ]
    kcols = st.columns(6)
    for col, (label, value, note) in zip(kcols, kpis):
        col.markdown(
            f"<div class='studio-dashboard dash-kpi'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>",
            unsafe_allow_html=True)

    st.markdown("<div class='studio-dashboard panel-label'>FEATURE DISTRIBUTIONS / PERFORMANCE</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    dark = dict(template="plotly_dark", paper_bgcolor="#071214", plot_bgcolor="#071214",
                font=dict(color="#FFFFFF", family="Inter, Segoe UI, sans-serif", size=13),
                title_font=dict(color="#FFFFFF", size=16),
                legend=dict(font=dict(color="#FFFFFF")),
                margin=dict(l=35,r=20,t=55,b=40), height=330,
                xaxis=dict(gridcolor="#153338", title_font=dict(color="#FFFFFF"),
                           tickfont=dict(color="#EAF7F7")),
                yaxis=dict(gridcolor="#153338", title_font=dict(color="#FFFFFF"),
                           tickfont=dict(color="#EAF7F7")))
    if numeric:
        col_a = numeric[0]
        values = pd.to_numeric(df[col_a], errors="coerce").dropna()
        with left:
            st.markdown(f"<div class='studio-dashboard panel-label'>DISTRIBUTION / {col_a}</div>", unsafe_allow_html=True)
            fig = go.Figure(go.Histogram(x=values, nbinsx=28, marker_color="#00c7d9", name="Frequency"))
            fig.update_layout(**dark, title=f"{col_a} frequency")
            st.plotly_chart(fig, width="stretch", config={"displaylogo":False})
        col_b = numeric[1] if len(numeric) > 1 else numeric[0]
        values_b = pd.to_numeric(df[col_b], errors="coerce").dropna()
        with right:
            st.markdown(f"<div class='studio-dashboard panel-label'>FEATURE PROFILE / {col_b}</div>", unsafe_allow_html=True)
            fig = go.Figure(go.Box(y=values_b, name=col_b, marker_color="#12c9d7",
                                   line_color="#12c9d7", fillcolor="rgba(18,201,215,.22)",
                                   boxpoints="outliers"))
            fig.update_layout(**dark, title=f"{col_b} spread and possible outliers", showlegend=False)
            st.plotly_chart(fig, width="stretch", config={"displaylogo":False})
    else:
        left.info("No numeric columns available for distribution charts.")
        right.info("Upload numeric features to unlock these charts.")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.markdown("<div class='studio-dashboard panel-label'>DATA QUALITY / COMPLETENESS</div>", unsafe_allow_html=True)
        quality = pd.DataFrame({"Feature":df.columns.astype(str),
            "Complete %":((1-df.isna().mean())*100).round(2).values})
        quality = quality.sort_values("Complete %")
        fig = go.Figure(go.Bar(x=quality["Complete %"], y=quality["Feature"], orientation="h",
            marker=dict(color=quality["Complete %"],colorscale=[[0,"#e8799b"],[.55,"#12a9bd"],[1,"#47e0b0"]]),
            text=quality["Complete %"].map(lambda x:f"{x:.1f}%"),textposition="outside"))
        quality_layout = {
            **dark,
            "height": max(300, min(520, 38 * len(quality) + 100)),
            "xaxis": {**dark["xaxis"], "range": [0, 110]},
        }
        fig.update_layout(**quality_layout, title="Completeness by feature")
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
    with lower_right:
        st.markdown("<div class='studio-dashboard panel-label'>DATA MIX / FEATURE TYPES</div>", unsafe_allow_html=True)
        types = pd.Series({"Numeric":len(numeric),"Categorical / Other":len(categorical)})
        fig = go.Figure(go.Pie(labels=types.index,values=types.values,hole=.68,
            marker=dict(colors=["#00c7d9","#e78bb2"],line=dict(color="#071214",width=3)),
            textinfo="label+percent", textfont=dict(color="#FFFFFF", size=13)))
        fig.update_layout(**dark,title="Feature type composition",showlegend=False)
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False})

    st.markdown("<div class='studio-dashboard panel-label'>QUICK ACTIONS</div>", unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    if a.button("Explore data",width="stretch",key="dash_eda"):
        st.session_state.page="🔬 Advanced EDA"; st.rerun()
    if b.button("Clean dataset",width="stretch",key="dash_clean"):
        st.session_state.page="🧹 Impute"; st.rerun()
    if c.button("Train ML model",width="stretch",key="dash_ml"):
        st.session_state.page="🤖 Modeling"; st.rerun()
    if d.button("Deep learning",width="stretch",key="dash_dl"):
        st.session_state.page="🧠 Deep Learning"; st.rerun()
    st.markdown("<div class='studio-dashboard kpi-note'>DATA ANALYSIS STUDIO · LIVE DATASET SNAPSHOT · INTERACTIVE CHARTS</div>",
                unsafe_allow_html=True)
# =====================================================================
# PAGE: ADVANCED EDA
# =====================================================================
elif page == "🔬 Advanced EDA":
    st.subheader("Advanced Exploratory Data Analysis")
    numeric_cols=[c for c in df.columns if is_numeric(df[c])]
    cat_cols=[c for c in df.columns if c not in numeric_cols]
    e1,e2=st.columns(2)
    with e1:
        st.markdown("#### Numeric distribution")
        if numeric_cols:
            selected=e1.selectbox("Choose numeric feature",numeric_cols,key="eda_num")
            show(px.histogram(df,x=selected,marginal="box",title=f"Distribution of {selected}"),360)
    with e2:
        st.markdown("#### Category frequency")
        if cat_cols:
            selected_cat=e2.selectbox("Choose category",cat_cols,key="eda_cat")
            vc=df[selected_cat].astype(str).value_counts().head(15).rename_axis("Category").reset_index(name="Count")
            show(px.bar(vc,x="Category",y="Count",title=f"Top values in {selected_cat}"),360)
    if len(numeric_cols)>=2:
        st.markdown("#### Correlation explorer")
        corr=df[numeric_cols].corr(numeric_only=True)
        show(px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",title="Pearson correlation matrix"),500)
        pairs=corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack().reset_index()
        pairs.columns=["Feature A","Feature B","Correlation"]
        pairs["Absolute correlation"]=pairs["Correlation"].abs()
        st.markdown("**Strongest numeric relationships**")
        st.dataframe(pairs.sort_values("Absolute correlation",ascending=False).head(10).drop(columns="Absolute correlation").round(3),hide_index=True)
    st.markdown("#### Data quality profile")
    profile=pd.DataFrame({"Column":df.columns,"Type":[str(t) for t in df.dtypes],"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(2).values,"Unique":df.nunique(dropna=True).values})
    st.dataframe(profile,hide_index=True,width="stretch")

# =====================================================================
# PAGE: FEATURE ENGINEERING
# =====================================================================
elif page == "🛠️ Feature Engineering":
    st.subheader("Feature Engineering Workbench")
    st.caption("Create useful model inputs while keeping the original dataset available through Reset.")
    mode=st.radio("Operation",["Create interaction feature","Log transform numeric feature","Extract date parts","Remove selected columns"],horizontal=True)
    numeric_cols=[c for c in df.columns if is_numeric(df[c])]
    if mode=="Create interaction feature":
        if len(numeric_cols)<2: st.warning("At least two numeric columns are required.")
        else:
            a,b=st.columns(2); ca=a.selectbox("First feature",numeric_cols); cb=b.selectbox("Second feature",[x for x in numeric_cols if x!=ca]); new_name=st.text_input("New feature name",f"{ca}_x_{cb}")
            if st.button("Create interaction feature",type="primary"):
                if new_name in df.columns: st.error("That column name already exists.")
                else:
                    st.session_state.df[new_name]=pd.to_numeric(df[ca],errors="coerce")*pd.to_numeric(df[cb],errors="coerce")
                    st.success(f"Created {new_name}."); st.rerun()
    elif mode=="Log transform numeric feature":
        if numeric_cols:
            col=st.selectbox("Numeric feature",numeric_cols); shift=st.checkbox("Shift values to make all values positive",value=True); name=st.text_input("New feature name",f"log_{col}")
            if st.button("Apply log transform",type="primary"):
                values=pd.to_numeric(df[col],errors="coerce"); offset=max(0.0,1.0-float(values.min())) if shift and values.notna().any() else 0.0
                if (values+offset < 0).any(): st.error("Log transform requires non-negative values. Enable shift or choose another feature.")
                elif name in df.columns: st.error("That column name already exists.")
                else: st.session_state.df[name]=np.log1p(values+offset); st.success(f"Created {name}."); st.rerun()
        else: st.warning("No numeric columns found.")
    elif mode=="Extract date parts":
        date_col=st.selectbox("Date column",df.columns); parsed=pd.to_datetime(df[date_col],errors="coerce")
        if st.button("Extract year, month and day",type="primary"):
            st.session_state.df[f"{date_col}_year"]=parsed.dt.year
            st.session_state.df[f"{date_col}_month"]=parsed.dt.month
            st.session_state.df[f"{date_col}_day"]=parsed.dt.day
            st.success("Date parts created."); st.rerun()
    else:
        remove=st.multiselect("Columns to remove",df.columns.tolist())
        if st.button("Remove selected columns",type="primary",disabled=not remove):
            st.session_state.df=st.session_state.df.drop(columns=remove); st.success("Selected columns removed."); st.rerun()
    st.markdown("#### Current feature preview")
    st.dataframe(st.session_state.df.head(20),width="stretch")

# =====================================================================
# PAGE: OVERVIEW
# =====================================================================
if page == "📄 Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Null cells", f"{int(df.isnull().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    g1, g2 = st.columns(2)
    completeness = 100 * (1 - df.isnull().sum().sum() / max(df.size, 1))
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=float(completeness),
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Data completeness"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#6366f1"},
               "steps": [{"range": [0, 70], "color": "#fee2e2"},
                         {"range": [70, 90], "color": "#fef3c7"},
                         {"range": [90, 100], "color": "#dcfce7"}]},
    ))
    with g1:
        show(gauge, 300)
    groups = pd.Series({c: dtype_group(df[c]) for c in df.columns}).value_counts()
    donut = go.Figure(go.Pie(labels=groups.index.tolist(), values=groups.values.tolist(), hole=0.55,
                             marker=dict(colors=PALETTE)))
    donut.update_layout(title="Column types")
    with g2:
        show(donut, 300)

    st.subheader("Data Preview")
    n_rows = st.slider("Rows to show", 5, 100, 10)
    st.dataframe(df.head(n_rows))
    st.caption("Tables are interactive: scroll, sort by clicking a header, resize or drag columns, "
               "search, and open fullscreen.")

    st.subheader("Columns and Data Types")
    info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data type": df.dtypes.astype(str).values,
            "Non-null": df.notna().sum().values,
            "Unique values": df.nunique().values,
        }
    )
    st.dataframe(info, hide_index=True)

    st.download_button(
        "⬇️ Download current data as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="data.csv",
        mime="text/csv",
    )

# =====================================================================
# PAGE: NULL VALUES
# =====================================================================
elif page == "❓ Null Values":
    st.subheader("Null Values by Column")
    report = null_report(df)
    if report.empty:
        st.success("🎉 No null values found in this dataset.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Columns with nulls", len(report))
        c2.metric("Total null cells", f"{int(report['Null count'].sum()):,}")
        st.dataframe(report, hide_index=True)

        fig = px.bar(report.sort_values("Null %"), x="Null %", y="Column", orientation="h",
                     text="Null count", color="Null %",
                     color_continuous_scale=["#a5b4fc", "#6366f1", "#ef4444"])
        fig.update_traces(textposition="outside")
        fig.update_coloraxes(showscale=False)
        fig.update_layout(title="Share of missing values per column")
        show(fig, max(280, 55 * len(report) + 120))

        miss = df.head(300).isnull().T.astype(int)
        fig2 = px.imshow(miss, aspect="auto", color_continuous_scale=[[0, "#e0e7ff"], [1, "#ef4444"]])
        fig2.update_coloraxes(showscale=False)
        fig2.update_layout(title="Missing-value map (first 300 rows, red = missing)")
        show(fig2, max(280, 28 * df.shape[1] + 120))
        st.caption("Go to the 🧹 Impute page to fill these automatically.")

# =====================================================================
# PAGE: SUMMARY STATISTICS
# =====================================================================
elif page == "📈 Summary":
    st.subheader("Summary Statistics")
    if st.button("📊 Print summary statistics", type="primary"):
        st.session_state.show_summary = True
    if st.session_state.get("show_summary"):
        st.dataframe(df.describe(include="all").T)
        if st.button("Hide summary"):
            st.session_state.show_summary = False
            st.rerun()
    else:
        st.info("Click the button to see count, mean, std, min, max, quartiles and more.")

# =====================================================================
# PAGE: IMPUTE
# =====================================================================
elif page == "🧹 Impute":
    st.subheader("Data Cleaning & Preprocessing Lab")
    st.caption("Preview changes before applying them. Use Reset to original data in the sidebar to undo.")
    missing_tab, duplicate_tab, outlier_tab = st.tabs(["Missing values", "Duplicate rows", "Outlier detection"])

    with missing_tab:
        st.markdown("### Missing value treatment")
        report = null_report(df)
        if report.empty and "impute_log" not in st.session_state:
            st.success("This dataset has no null values.")
        else:
            if not report.empty:
                st.dataframe(report, hide_index=True, width="stretch")
                strategy = st.radio("Numeric imputation strategy", ["median", "mean"], horizontal=True)
                if st.button("Impute missing values", type="primary"):
                    new_df, log = impute_missing(df, strategy)
                    st.session_state.df = new_df
                    st.session_state.impute_log = log
                    for k in ("rec","result","dl_result","model_bytes_sk","model_bytes_dl"):
                        st.session_state.pop(k,None)
                    st.rerun()
            else:
                st.success("All missing values are filled.")
            if "impute_log" in st.session_state and not st.session_state.impute_log.empty:
                st.dataframe(st.session_state.impute_log, hide_index=True)

    with duplicate_tab:
        duplicate_count = int(df.duplicated().sum())
        st.metric("Duplicate rows detected", f"{duplicate_count:,}")
        st.caption("Exact duplicates are rows where every column matches.")
        if duplicate_count:
            st.dataframe(df.loc[df.duplicated(keep="first")].head(30),width="stretch")
            if st.button("Remove duplicate rows",type="primary",key="remove_duplicate_rows"):
                st.session_state.df = df.drop_duplicates(keep="first").reset_index(drop=True)
                for k in ("rec","result","dl_result","automl_result","dl_tuning"):
                    st.session_state.pop(k,None)
                st.rerun()
        else:
            st.success("No duplicate rows found.")

    with outlier_tab:
        st.markdown("### IQR outlier detection")
        numeric_cols_clean = [c for c in df.columns if is_numeric(df[c])]
        if not numeric_cols_clean:
            st.info("No numeric columns available.")
        else:
            selected_cols = st.multiselect("Numeric columns to inspect",numeric_cols_clean,
                default=numeric_cols_clean,key="outlier_cols_to_check")
            factor = st.select_slider("IQR sensitivity",[1.0,1.5,2.0,3.0],value=1.5,key="outlier_iqr_factor")
            mask_table = pd.DataFrame(False,index=df.index,columns=selected_cols)
            bounds, summary = {}, []
            for col in selected_cols:
                vals = pd.to_numeric(df[col],errors="coerce")
                q1,q3 = vals.quantile([.25,.75]); spread=q3-q1
                if pd.notna(spread) and spread > 0:
                    low,high=q1-factor*spread,q3+factor*spread
                    mask=(vals<low)|(vals>high)
                    mask_table[col]=mask.fillna(False)
                    bounds[col]=(low,high)
                    summary.append({"Feature":col,"Lower bound":round(float(low),4),
                                    "Upper bound":round(float(high),4),"Outlier values":int(mask.sum())})
                else:
                    summary.append({"Feature":col,"Lower bound":"—","Upper bound":"—","Outlier values":0})
            outlier_rows = int(mask_table.any(axis=1).sum()) if selected_cols else 0
            st.metric("Rows containing outliers",f"{outlier_rows:,}")
            if summary:
                st.dataframe(pd.DataFrame(summary),hide_index=True,width="stretch")
            if outlier_rows:
                st.markdown("**Preview of affected rows**")
                st.dataframe(df.loc[mask_table.any(axis=1)].head(30),width="stretch")
                treatment=st.radio("Treatment",["Remove outlier rows","Cap values to IQR limits"],
                                   horizontal=True,key="outlier_treatment")
                if st.button("Apply outlier treatment",type="primary",key="apply_outlier_cleaning"):
                    if treatment=="Remove outlier rows":
                        st.session_state.df=df.loc[~mask_table.any(axis=1)].reset_index(drop=True)
                    else:
                        updated=df.copy()
                        for col,(low,high) in bounds.items():
                            updated[col]=pd.to_numeric(updated[col],errors="coerce").clip(low,high)
                        st.session_state.df=updated
                    for k in ("rec","result","dl_result","automl_result","dl_tuning"):
                        st.session_state.pop(k,None)
                    st.rerun()
            else:
                st.success("No IQR outliers detected in the selected columns.")
    if report.empty and "impute_log" not in st.session_state:
        st.success("🎉 This dataset has no null values, nothing to impute.")
    else:
        if not report.empty:
            st.dataframe(report, hide_index=True)
            strategy = st.radio(
                "How should numeric columns be filled?", ["median", "mean"], horizontal=True,
                help="Median is safer when a column has outliers. Text/category columns always use the most frequent value.",
            )
            if st.button("✨ Impute missing values automatically", type="primary"):
                new_df, log = impute_missing(df, strategy)
                st.session_state.df = new_df
                st.session_state.impute_log = log
                for k in ("rec", "result", "dl_result", "model_bytes_sk", "model_bytes_dl"):
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            st.success("✅ All null values are filled.")

        if "impute_log" in st.session_state and not st.session_state.impute_log.empty:
            st.markdown("**What was filled:**")
            st.dataframe(st.session_state.impute_log, hide_index=True)
            if not null_report(df).empty:
                st.warning("Some columns are completely empty, so they could not be filled.")
            st.caption("The cleaned data is now used on every page. Use 'Reset to original data' in the sidebar to undo.")

# =====================================================================
# PAGE: CHARTS (Plotly)
# =====================================================================
elif page == "🎨 Charts":
    st.subheader("Interactive Charts")
    st.caption("Hover for details, drag to zoom, double-click to reset, and use the camera icon to save a picture.")
    numeric_cols = [c for c in df.columns if is_numeric(df[c])]
    category_cols = [c for c in df.columns if not is_numeric(df[c])]
    all_cols = df.columns.tolist()
    none_fmt = lambda v: "— none —" if v is None else v

    chart = st.selectbox(
        "Chart type",
        ["Histogram", "Box plot", "Violin plot", "Scatter plot", "Bar (counts)", "Pie chart",
         "Correlation heatmap", "Scatter matrix"],
    )
    fig, height = None, 460

    if chart in ("Histogram", "Box plot", "Violin plot", "Scatter plot", "Correlation heatmap",
                 "Scatter matrix") and not numeric_cols:
        st.warning("This dataset has no numeric columns for this chart.")

    elif chart == "Histogram":
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Column", numeric_cols)
        color = c2.selectbox("Color by (optional)", [None] + category_cols, format_func=none_fmt)
        bins = c3.slider("Bins", 5, 100, 30)
        fig = px.histogram(df, x=col, color=color, nbins=bins, marginal="box", opacity=0.85,
                           barmode="overlay" if color else "relative")

    elif chart in ("Box plot", "Violin plot"):
        c1, c2 = st.columns(2)
        y = c1.selectbox("Numeric column", numeric_cols)
        x = c2.selectbox("Group by (optional)", [None] + category_cols, format_func=none_fmt)
        if chart == "Box plot":
            fig = px.box(df, y=y, x=x, color=x, points="outliers")
        else:
            fig = px.violin(df, y=y, x=x, color=x, box=True, points=False)

    elif chart == "Scatter plot":
        if len(numeric_cols) < 2:
            st.warning("A scatter plot needs at least two numeric columns.")
        else:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("X axis", numeric_cols, index=0)
            y = c2.selectbox("Y axis", numeric_cols, index=1)
            color = c3.selectbox("Color by (optional)", [None] + all_cols, format_func=none_fmt)
            plot_df = df.sample(min(len(df), 8000), random_state=1)
            fig = px.scatter(plot_df, x=x, y=y, color=color, opacity=0.7)
            if len(df) > 8000:
                st.caption("Showing a random sample of 8,000 points to keep the chart fast.")

    elif chart in ("Bar (counts)", "Pie chart"):
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", all_cols)
        top_n = c2.slider("Show top N values", 3, 50, 10)
        vc = df[col].value_counts().head(top_n)
        counts = pd.DataFrame({"Category": vc.index.astype(str), "Count": vc.values})
        if chart == "Bar (counts)":
            fig = px.bar(counts, x="Category", y="Count", color="Count", text="Count",
                         color_continuous_scale=["#a5b4fc", "#6366f1", "#4338ca"])
            fig.update_coloraxes(showscale=False)
        else:
            fig = px.pie(counts, names="Category", values="Count", hole=0.45)

    elif chart == "Correlation heatmap":
        if len(numeric_cols) < 2:
            st.warning("A correlation heatmap needs at least two numeric columns.")
        else:
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig.update_layout(title="Correlation between numeric columns")

    elif chart == "Scatter matrix":
        dims = st.multiselect("Columns", numeric_cols, default=numeric_cols[:4])
        color = st.selectbox("Color by (optional)", [None] + category_cols, format_func=none_fmt)
        if len(dims) < 2:
            st.warning("Select at least two columns.")
        else:
            plot_df = df.sample(min(len(df), 3000), random_state=1)
            fig = px.scatter_matrix(plot_df, dimensions=dims, color=color, opacity=0.6)
            fig.update_traces(diagonal_visible=False, marker=dict(size=4))
            height = 720

    if fig is not None:
        show(fig, height)

# =====================================================================
# PAGE: MODELING
# =====================================================================
elif page == "🤖 Modeling":
    st.subheader("Machine Learning")
    target, features, task, test_size, X, y = problem_setup(df)
    pre_config = preprocessing_controls(X, "ml_pre")
    X, y = clean_training_rows(X, y, pre_config)
    sig = (target, tuple(features), task, int(df.isnull().sum().sum()), len(df), tuple(sorted(pre_config.items())))

    # ---------- Step 1: recommendation ----------
    st.markdown("### Step 1: Find the best model for this dataset")
    if st.button("🔍 Suggest best model", type="primary"):
        with st.spinner("Comparing models with cross-validation..."):
            table, failed, n_used = recommend_models(X, y, task, pre_config=pre_config)
        st.session_state.rec = {"sig": sig, "table": table, "failed": failed, "n_used": n_used}
        st.session_state.pop("result", None)

    rec = st.session_state.get("rec")
    if rec and rec["sig"] == sig and not rec["table"].empty:
        table = rec["table"]
        n_cat = sum(1 for c in features if not is_numeric(df[c]))
        st.success(f"✅ Recommended model: **{table.iloc[0]['Model']}**")
        st.markdown(explain_choice(table, task, len(X), n_cat))
        st.dataframe(table.round(4), hide_index=True)
        fig = px.bar(table.sort_values("CV score"), x="CV score", y="Model", orientation="h",
                     color="CV score", text=table.sort_values("CV score")["CV score"].round(3),
                     color_continuous_scale=["#c7d2fe", "#6366f1", "#10b981"])
        fig.update_coloraxes(showscale=False)
        fig.update_layout(title="Model comparison (cross-validation score)")
        show(fig, 340)
        if rec["n_used"] < len(X):
            st.caption(f"To keep it fast, models were compared on a random sample of {rec['n_used']:,} rows.")
        for f in rec["failed"]:
            st.caption(f"Skipped: {f}")
        default_model = table.iloc[0]["Model"]
    else:
        default_model = "Random Forest"

    # ---------- Step 2: choose + train ----------
    st.markdown("### Step 2: Choose a model, train it and see the evaluation")
    model_names = list(get_models(task).keys())
    chosen = st.selectbox(
        "Model", model_names,
        index=model_names.index(default_model) if default_model in model_names else 0,
    )
    with st.expander(f"Why / when to use {chosen}?"):
        st.write(WHY[chosen])

    if st.button("🚀 Train and evaluate model", type="primary"):
        with st.spinner("Training and evaluating..."):
            result = train_and_evaluate(X, y, task, chosen, test_size, pre_config)
        result["sig"] = sig
        st.session_state.result = result
        st.session_state.pop("model_bytes_sk", None)

    result = st.session_state.get("result")
    if result and result["sig"] == sig:
        show_result(result)
        st.divider()
        prediction_form(result, "sk")
        model_download(result, "sk")

    st.divider()
    st.markdown("### ⚡ Advanced AutoML hyperparameter optimization")
    st.caption("Searches multiple parameter combinations using cross-validation on training data, then evaluates the selected configuration on the held-out test split.")
    automl_model = st.selectbox("Model to optimize", list(get_models(task).keys()), key="automl_model_choice")
    if st.button("⚡ Run advanced AutoML tuning", type="primary", key="run_automl_tuning"):
        with st.spinner("Searching model configurations. This may take a little while..."):
            try:
                tuned_res = automl_search_and_evaluate(X, y, task, automl_model, test_size, pre_config)
                tuned_res["sig"] = sig
                st.session_state.automl_result = tuned_res
                st.success(f"Best cross-validation score: {tuned_res['cv_score']:.4f}")
            except Exception as e:
                st.error(f"AutoML tuning could not complete: {e}")
    auto_res = st.session_state.get("automl_result")
    if auto_res and auto_res.get("sig") == sig:
        st.markdown("**Best parameters**")
        st.json(auto_res.get("best_params", {}))
        st.dataframe(auto_res.get("cv_results", pd.DataFrame()).head(8), width="stretch")
        st.markdown("**Tuned model hold-out evaluation**")
        show_result(auto_res)
        model_download(auto_res, "automl")

# =====================================================================
# PAGE: DEEP LEARNING
# =====================================================================
elif page == "🧠 Deep Learning":
    st.subheader("Deep Learning Lab")
    st.caption("Design a neural network, press train, and watch it learn live. Cyan lines are positive weights, "
               "pink lines are negative weights, and brighter neurons are more active.")
    target, features, task, test_size, X, y = problem_setup(df)
    pre_config = preprocessing_controls(X, "dl_pre")
    X, y = clean_training_rows(X, y, pre_config)
    sig = (target, tuple(features), task, int(df.isnull().sum().sum()), len(df), tuple(sorted(pre_config.items())))

    st.markdown("### 🤖 AI model tuning advisor")
    row_count, feature_count = X.shape
    suggested_width = 64 if row_count >= 2000 else 32
    suggested_layers = (suggested_width, max(16, suggested_width // 2))
    suggested_lr = 0.001 if row_count >= 1000 else 0.003
    suggested_batch = 64 if row_count < 5000 else 128
    st.info(
        f"Initial dataset-aware suggestion: hidden layers {suggested_layers}, ReLU activation, "
        f"learning rate {suggested_lr}, batch size {suggested_batch}, alpha 0.0001. "
        "Use the tuning search to compare candidate settings on validation folds."
    )
    if st.button("🔎 Run quick AI hyperparameter search"):
        with st.spinner("Testing neural-network configurations with cross-validation..."):
            try:
                tune_table, tune_rows = quick_tune_neural_network(
                    X, y, task, pre_config, suggested_layers, suggested_lr
                )
                st.session_state.dl_tuning = {
                    "sig": sig,
                    "table": tune_table,
                    "best": tune_table.iloc[0].to_dict(),
                    "rows": tune_rows,
                }
            except Exception as tune_error:
                st.error(f"Automatic tuning could not complete: {tune_error}")

    tuning_result = st.session_state.get("dl_tuning")
    tuned = tuning_result["best"] if tuning_result and tuning_result.get("sig") == sig else None
    if tuning_result and tuning_result.get("sig") == sig:
        st.success(
            f"Best tested configuration: {tuple(tuned['layers'])}, {tuned['activation']}, "
            f"learning rate {tuned['lr']}, alpha {tuned['alpha']} "
            f"(CV score {tuned['CV score']:.3f})."
        )
        st.dataframe(tuning_result["table"].round(4), hide_index=True)
        st.caption(f"Search used {tuning_result['rows']:,} rows. Final test data remains separate.")
    tuning_mode = st.radio("Tuning mode", ["AI suggested settings", "Manual tuning"], horizontal=True)
    if tuning_mode == "AI suggested settings":
        active_layers = tuple(tuned["layers"]) if tuned else suggested_layers
        default_layers_txt = ", ".join(str(v) for v in active_layers)
        default_activation = tuned["activation"] if tuned else "relu"
        default_lr = float(tuned["lr"]) if tuned else suggested_lr
        default_batch = suggested_batch
        default_alpha = float(tuned["alpha"]) if tuned else 0.0001
    else:
        default_layers_txt = "64, 32"
        default_activation = "relu"
        default_lr = 0.003
        default_batch = 128
        default_alpha = 0.0001

    st.markdown("### ⚙️ Network design")
    a1, a2, a3, a4 = st.columns(4)
    layers_txt = a1.text_input("Hidden layers (neurons, comma separated)", default_layers_txt,
                               help="Example: 64, 32. Up to 4 layers, 1 to 512 neurons each.")
    activation = a2.selectbox("Activation", ["relu", "tanh", "logistic"],
                              index=["relu", "tanh", "logistic"].index(default_activation))
    lr = a3.select_slider("Learning rate", [0.0005, 0.001, 0.003, 0.01, 0.03], value=default_lr)
    epochs = a4.slider("Epochs", 10, 200, 60, 5)
    b1, b2, b3 = st.columns(3)
    batch = b1.select_slider("Batch size", [32, 64, 128, 256, 512], value=default_batch)
    alpha = b2.select_slider("L2 regularization (alpha)", [0.00001, 0.0001, 0.001, 0.01], value=default_alpha)
    speed = b3.select_slider("Animation speed", ["Slow", "Normal", "Fast"], value="Fast")
    c1, c2 = st.columns(2)
    animate = c1.toggle("Animate every epoch", True)
    update_every = c2.select_slider("Refresh animation every N epochs", [1, 2, 5, 10], value=2)

    layers = parse_layers(layers_txt)
    if layers is None:
        st.error("Hidden layers must be 1 to 4 whole numbers between 1 and 512, like: 64, 32")
        st.stop()
    n_classes = y.nunique() if task == "Classification" else 1
    out_units = n_classes if n_classes > 2 else 1
    st.info("Architecture: input → " + " → ".join(str(n) for n in layers) + f" → output ({out_units})")

    if st.button("🚀 Start training", type="primary"):
        for k in ("model_bytes_dl",):
            st.session_state.pop(k, None)
        st.markdown("### 🔴 Live training")
        left, right = st.columns([3, 2])
        ui = {"net": left.empty(), "curve": right.empty(), "status": st.empty(), "bar": st.progress(0.0)}
        delay = {"Slow": 0.35, "Normal": 0.12, "Fast": 0.0}[speed]
        res = train_deep_learning(X, y, task, test_size, layers, activation, lr, epochs, batch, animate, delay, ui, pre_config, alpha, update_every)
        res["sig"] = sig
        st.session_state.dl_result = res
        st.rerun()

    dres = st.session_state.get("dl_result")
    if dres and dres["sig"] == sig:
        show_result(dres)
        st.divider()
        prediction_form(dres, "dl")
        model_download(dres, "dl")

# =====================================================================
# PAGE: EXPLAINABILITY
# =====================================================================
elif page == "🔍 Explainability":
    st.subheader("Model Explainability & Diagnostics")
    candidates=[]
    for key,label in (("result","Machine Learning"),("dl_result","Deep Learning")):
        obj=st.session_state.get(key)
        if obj: candidates.append((label,obj))
    if not candidates:
        st.info("Train a model in Machine Learning or Deep Learning first. Its feature importance and diagnostics will appear here.")
    else:
        labels=[x[0] for x in candidates]
        selected=st.selectbox("Select trained model",labels)
        res=dict(candidates[labels.index(selected)][1])
        st.markdown(f"### {res['model']} — {res['task']}")
        st.write(result_comment(res))
        imp=res.get("importance")
        if imp is not None and not imp.empty:
            st.markdown("#### Permutation feature importance")
            st.caption("Importance measures how much the held-out score changes when one feature is shuffled. It is a diagnostic, not proof of causation.")
            imp=imp.sort_values("Importance",ascending=False)
            show(px.bar(imp.head(20).sort_values("Importance"),x="Importance",y="Feature",orientation="h",title="Most influential features"),max(360,25*min(20,len(imp))+100))
            st.dataframe(imp.round(5),hide_index=True)
            st.markdown("#### SHAP explanation (optional advanced view)")
            st.caption("SHAP explains how input features contribute to individual model predictions. It is an explanation tool, not proof of cause.")
            if st.button("✨ Generate SHAP summary", type="primary", key="generate_shap_summary"):
                try:
                    import shap
                    import matplotlib.pyplot as plt
                    pipe = res.get("pipe")
                    if pipe is None:
                        raise ValueError("This saved model does not contain a fitted preprocessing pipeline.")
                    pre = pipe.named_steps["pre"]
                    estimator = pipe.named_steps["model"]
                    raw_X = res.get("X_test_raw")
                    if raw_X is None:
                        raise ValueError("Raw held-out feature rows are unavailable. Retrain this model first.")
                    sample = raw_X.sample(min(80, len(raw_X)), random_state=42)
                    transformed = pre.transform(sample)
                    if hasattr(transformed, "toarray"):
                        transformed = transformed.toarray()
                    transformed = np.asarray(transformed)
                    try:
                        feature_names = list(pre.get_feature_names_out())
                    except Exception:
                        feature_names = [f"Feature {i+1}" for i in range(transformed.shape[1])]
                    if transformed.shape[1] > 60:
                        transformed = transformed[:, :60]
                        feature_names = feature_names[:60]
                    explainer = shap.Explainer(estimator.predict, transformed[:min(25, len(transformed))])
                    shap_values = explainer(transformed[:min(60, len(transformed))])
                    fig_shap = plt.figure(figsize=(10, 6))
                    shap.summary_plot(shap_values, transformed[:min(60, len(transformed))], feature_names=feature_names, show=False, max_display=15)
                    st.pyplot(plt.gcf(), clear_figure=True)
                    plt.close(fig_shap)
                except ImportError:
                    st.warning("SHAP is not installed. Run: pip install shap")
                except Exception as shap_error:
                    st.error(f"SHAP explanation could not be generated for this model: {shap_error}")
        st.markdown("#### Generalisation check")
        gap=float(res.get("train_score",0)-res.get("test_score",0))
        g1,g2,g3=st.columns(3); g1.metric("Training score",f"{res.get('train_score',0):.3f}"); g2.metric("Test score",f"{res.get('test_score',0):.3f}"); g3.metric("Train-test gap",f"{gap:.3f}")
        if gap>0.1: st.warning("Possible overfitting: training performance is notably higher than test performance.")
        elif gap < -0.1: st.info("Test score exceeds training score; consider checking split variability and data size.")
        else: st.success("Training and test scores are reasonably close.")
        if res["task"]=="Classification" and "cm" in res:
            st.markdown("#### Per-class performance")
            st.dataframe(res["report"].round(3),width="stretch")

# =====================================================================
# PAGE: REPORTS & EXPORT
# =====================================================================
elif page == "📦 Reports & Export":
    st.subheader("Reports, Downloads & Project Export")
    st.markdown("#### Dataset exports")
    a,b,c=st.columns(3)
    a.download_button("Download CSV",df.to_csv(index=False).encode("utf-8"),"analysis_dataset.csv","text/csv",width="stretch")
    b.download_button("Download Excel",(lambda: (lambda buf: (df.to_excel(buf,index=False),buf.getvalue())[1])(io.BytesIO()))(),"analysis_dataset.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",width="stretch")
    profile={"generated_at":datetime.now().isoformat(timespec="seconds"),"rows":int(df.shape[0]),"columns":int(df.shape[1]),"missing_cells":int(df.isna().sum().sum()),"duplicate_rows":int(df.duplicated().sum()),"columns_profile":{str(col):{"dtype":str(df[col].dtype),"missing":int(df[col].isna().sum()),"unique":int(df[col].nunique(dropna=True))} for col in df.columns}}
    c.download_button("Download data profile JSON",json.dumps(profile,indent=2,default=str).encode("utf-8"),"data_profile.json","application/json",width="stretch")
    st.divider()
    st.markdown("#### Model evaluation report")
    trained=[("Machine Learning",st.session_state.get("result")),("Deep Learning",st.session_state.get("dl_result"))]
    trained=[(name,obj) for name,obj in trained if obj]
    if trained:
        name,res=trained[-1]
        report_lines=["DATA ANALYSIS STUDIO — MODEL REPORT",f"Generated: {datetime.now().isoformat(timespec='seconds')}",f"Model: {res['model']}",f"Task: {res['task']}",f"Target: {res['target']}",f"Training rows: {res['n_train']}",f"Test rows: {res['n_test']}","", "METRICS"]+[f"{k}: {v:.5f}" for k,v in res["metrics"].items()]+["",f"Training score: {res['train_score']:.5f}",f"Test score: {res['test_score']:.5f}","", "Feature importance (permutation)"]+[f"{r.Feature}: {r.Importance:.6f}" for r in res["importance"].itertuples()]
        report_text="\n".join(report_lines)
        try:
            pdf_bytes = create_pdf_report(df, res)
            st.download_button("📄 Download professional PDF report", pdf_bytes, "data_analysis_studio_report.pdf", "application/pdf", type="primary", width="stretch")
        except ImportError:
            st.warning("PDF export requires ReportLab. Install it with: pip install reportlab")
        st.download_button("Download model report (.txt)",report_text.encode("utf-8"),"model_evaluation_report.txt","text/plain",type="primary")
        st.code(report_text,language="text")
        st.caption("The trained model can be exported from its own Modeling or Deep Learning page.")
    else:
        st.info("Train a model first to unlock its evaluation report and feature-importance export.")

# =====================================================================
# CREATOR LINKS
# =====================================================================
st.markdown(
    """
    <div style="text-align:center;padding:18px 8px;margin-top:28px;border-top:1px solid #dbeafe">
      <b>Data Analysis Studio</b> · Built for learning Machine Learning & Deep Learning<br>
      <a href="https://github.com/ahsanullahghani000-png/Data-Science-AI-projects" target="_blank">GitHub Repository</a>
      &nbsp; · &nbsp;
      <a href="https://www.linkedin.com/in/ahsan-ghani-843434351/" target="_blank">LinkedIn Profile</a>
    </div>
    """,
    unsafe_allow_html=True,
)
