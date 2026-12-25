import joblib
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


DATA_PATH = Path(__file__).with_name("Student Social Media And Mental Health Impact.csv")
MODEL_PATH = Path(__file__).with_name("Mental_Health_App_Pipeline.joblib")

SKEWED_COLUMNS = ["Study_Hours"]
NUMERIC_COLUMNS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COLUMNS = ["Stress_Level"]
NOMINAL_COLUMNS = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Country",
]
FEATURE_COLUMNS = (
    SKEWED_COLUMNS + NUMERIC_COLUMNS + ORDINAL_COLUMNS + NOMINAL_COLUMNS
)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)
    return df


@st.cache_resource
def train_or_load_model(df):
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            X = df[FEATURE_COLUMNS]
            y = df["Mental_Health_Score"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42
            )
            predictions = model.predict(X_test)
            metrics = {
                "R2": r2_score(y_test, predictions),
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
            }
            return model, X_train, X_test, y_train, y_test, metrics
        except (OSError, ValueError, KeyError, AttributeError):
            pass

    skewed_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    ordinal_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "encode",
            OrdinalEncoder(
                categories=[["Low", "Medium", "High", "Very High"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ])
    nominal_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("skewed", skewed_pipeline, SKEWED_COLUMNS),
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("ordinal", ordinal_pipeline, ORDINAL_COLUMNS),
        ("nominal", nominal_pipeline, NOMINAL_COLUMNS),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "random_forest",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        ),
    ])
    X = df[FEATURE_COLUMNS]
    y = df["Mental_Health_Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
    }
    joblib.dump(model, MODEL_PATH)
    return model, X_train, X_test, y_train, y_test, metrics


st.set_page_config(
    page_title="MindScope | Student Wellbeing Explorer",
    page_icon="✨",
    layout="wide",
)

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

theme_spacer, theme_control = st.columns([20, 1.1], vertical_alignment="center")
with theme_control:
    dark_mode = st.toggle(
        "🌙 Dark",
        value=st.session_state.theme == "Dark",
        key="theme_toggle",
    )
    st.session_state.theme = "Dark" if dark_mode else "Light"

is_dark = st.session_state.theme == "Dark"
dark_css = """
    .stApp { background:linear-gradient(180deg,#111827 0,#0b1020 55%,#090d18 100%) !important; color:#e5e7eb !important; }
    h1,h2,h3,p,span,label,[data-testid="stMarkdownContainer"] { color:inherit; }
    [data-testid="stTabs"] [role="tablist"], [data-testid="stMetric"], [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"], [data-testid="stVerticalBlockBorderWrapper"] { background:#141d2e !important; border-color:#273249 !important; box-shadow:0 16px 38px rgba(0,0,0,.22) !important; }
    [data-testid="stTabs"] [role="tab"] { color:#aeb8ca; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:#141d2e !important; }
    [data-testid="stCaptionContainer"] { color:#9ca3af !important; }
    [data-baseweb="select"] > div, [data-testid="stNumberInput"] > div { background:#172033 !important; border-color:#344158 !important; }
    .section-eyebrow { color:#a5b4fc; }
"""

theme_extra = dark_css if is_dark else ""
st.markdown(
    (
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');
    :root { --ink:#172033; --muted:#64748b; --brand:#5b5bd6; --brand2:#8b5cf6; --cyan:#06b6d4; }
    .stApp { background: linear-gradient(180deg,#f7f8ff 0,#f8fafc 42%,#ffffff 100%); color:var(--ink); }
    #MainMenu, footer { visibility:hidden; }
    [data-testid="stDecoration"] { display:none; }
    [data-testid="stSidebar"] { background:#111827; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1280px; padding-top: 1.25rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family:'Manrope', sans-serif !important; }
    h1 { letter-spacing:-.04em; }
    [data-testid="stMainBlockContainer"] { max-width:1280px; }
    [data-testid="stCaptionContainer"] { color:#64748b !important; }
    [data-testid="stTabs"] [role="tablist"] { gap:.35rem; width:fit-content; max-width:100%; background:rgba(255,255,255,.92); border:1px solid #e8edf5; border-radius:18px; padding:.42rem; box-shadow:0 12px 34px rgba(30,41,59,.08); margin:0 auto 1.5rem; }
    [data-testid="stTabs"] [role="tab"] { border-radius:13px; padding:.62rem 1.05rem; color:#64748b; font-weight:700; white-space:nowrap; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] { background:linear-gradient(135deg,#5558d9,#7657d8); color:white; box-shadow:0 7px 16px rgba(79,70,229,.22); }
    [data-testid="stMetric"], [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { font-family:'DM Sans', sans-serif; }
    [data-testid="stMetric"] { background:white; border:1px solid #edf0f7; border-radius:18px; padding:1rem 1.2rem; box-shadow:0 10px 28px rgba(30,41,59,.07); }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { background:white; border-radius:22px; border:1px solid #edf0f7; padding:.35rem; box-shadow:0 14px 35px rgba(30,41,59,.06); overflow:hidden; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:white; border:1px solid #edf0f7 !important; border-radius:22px; box-shadow:0 14px 38px rgba(30,41,59,.065); }
    [data-testid="stVerticalBlockBorderWrapper"] > div { padding:.25rem; }
    .hero { position:relative; isolation:isolate; overflow:hidden; border-radius:28px; padding:2.55rem 3rem; margin-bottom:1.4rem; color:white; background:linear-gradient(118deg,#252b78 0%,#5b5bd6 54%,#7c3aed 78%,#0ea5e9 130%); box-shadow:0 24px 68px rgba(79,70,229,.25); }
    .hero:before { content:''; position:absolute; z-index:-1; width:420px; height:420px; border:70px solid rgba(255,255,255,.08); border-radius:50%; right:-190px; top:-250px; }
    .hero:after { content:''; position:absolute; z-index:-1; width:220px; height:220px; border-radius:50%; right:42px; bottom:-170px; background:rgba(34,211,238,.18); }
    .hero-kicker { display:inline-block; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.22); border-radius:999px; padding:.28rem .72rem; font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
    .hero h1 { color:white; font-size:3.15rem; line-height:.95; margin:.75rem 0 .55rem; }
    .hero p { color:#e0e7ff; max-width:790px; margin:0; font-size:1.03rem; line-height:1.65; }
    .hero-stats { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.25rem; }
    .hero-stat { background:rgba(255,255,255,.13); border:1px solid rgba(255,255,255,.16); border-radius:12px; padding:.52rem .75rem; font-size:.78rem; color:#f8fafc; backdrop-filter:blur(8px); }
    .hero-stat b { font-size:.94rem; margin-right:.28rem; }
    .section-eyebrow { color:#6366f1; font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.15rem; }
    .soft-card { background:white; border:1px solid #edf0f7; border-radius:18px; padding:1.15rem; box-shadow:0 10px 28px rgba(30,41,59,.055); }
    .stButton>button { width:100%; border-radius:13px; border:0; padding:.72rem 1.15rem; font-weight:800; background:linear-gradient(90deg,#4f46e5,#7c3aed); color:white; box-shadow:0 10px 22px rgba(79,70,229,.24); }
    .stButton>button:hover { transform:translateY(-1px); box-shadow:0 12px 24px rgba(79,70,229,.28); color:white; }
    [data-testid="stSlider"] [data-testid="stThumbValue"] { color:#4f46e5; font-weight:700; }
    [data-testid="stProgress"] > div > div > div > div { background:linear-gradient(90deg,#4f46e5,#06b6d4); }
    div[data-testid="stStatusWidget"] { border-radius:14px; display:none; }
    [data-baseweb="select"] > div, [data-testid="stNumberInput"] > div { border-radius:12px !important; background:#fff; }
    @media (max-width: 760px) {
      .block-container { padding: .75rem .8rem 3rem; }
      .hero { border-radius:22px; padding:1.65rem 1.35rem; }
      .hero h1 { font-size:2.35rem; }
      .hero p { font-size:.92rem; }
      [data-testid="stTabs"] [role="tablist"] { width:100%; overflow-x:auto; justify-content:flex-start; }
      [data-testid="stTabs"] [role="tab"] { padding:.55rem .72rem; font-size:.82rem; }
    }
    __THEME_EXTRA__
    </style>
    """
    ).replace("__THEME_EXTRA__", theme_extra),
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <span class="hero-kicker">Interactive wellbeing research</span>
      <h1>MindScope</h1>
      <p>Explore patterns in student lifestyle data, interact with an educational score model, and understand what the data can—and cannot—tell us.</p>
      <div class="hero-stats">
        <span class="hero-stat"><b>5,000</b> records</span>
        <span class="hero-stat"><b>13</b> variables</span>
        <span class="hero-stat"><b>80/20</b> train–test</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Preparing the dataset and model…"):
    df = load_data()
    model, X_train, X_test, y_train, y_test, metrics = train_or_load_model(df)

tab_predict, tab_overview, tab_explore, tab_model = st.tabs(
    ["✨ Prediction", "📊 Overview", "🔎 Explorer", "🧠 Model Insights"]
)

with tab_predict:
    st.markdown('<div class="section-eyebrow">Personal estimate</div>', unsafe_allow_html=True)
    st.subheader("Build a student profile")
    st.caption("Adjust the controls, then generate an educational estimate.")
    left, right = st.columns([2, 1])
    with left:
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input(
                "Age", min_value=18, max_value=100, value=int(df["Age"].median())
            )
            gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique()))
            academic = st.selectbox(
                "Academic level", sorted(df["Academic_Level"].dropna().unique())
            )
        with col2:
            usage = st.slider(
                "Daily social media usage (hours)",
                0.0,
                float(df["Avg_Daily_Usage_Hours"].max()),
                float(df["Avg_Daily_Usage_Hours"].median()),
                0.1,
            )
            unlocks = st.slider(
                "Daily unlocks",
                int(df["Daily_Unlocks"].min()),
                int(df["Daily_Unlocks"].max()),
                int(df["Daily_Unlocks"].median()),
            )
            study = st.slider(
                "Study hours",
                float(df["Study_Hours"].min()),
                float(df["Study_Hours"].max()),
                float(df["Study_Hours"].median()),
                0.1,
            )
        with col3:
            activity = st.slider(
                "Physical activity (hours)",
                0.0,
                float(df["Physical_Activity_Hours"].max()),
                float(df["Physical_Activity_Hours"].median()),
                0.1,
            )
            sleep = st.slider(
                "Sleep (hours/night)",
                float(df["Sleep_Hours_Per_Night"].min()),
                float(df["Sleep_Hours_Per_Night"].max()),
                float(df["Sleep_Hours_Per_Night"].median()),
                0.1,
            )
            stress = st.selectbox(
                "Stress level",
                ["Low", "Medium", "High", "Very High"],
                index=["Low", "Medium", "High", "Very High"].index(
                    df["Stress_Level"].mode().iat[0]
                ),
            )
        col4, col5, col6 = st.columns(3)
        with col4:
            platform = st.selectbox(
                "Most-used platform",
                sorted(df["Most_Used_Platform"].dropna().unique()),
            )
        with col5:
            purpose = st.selectbox(
                "Purpose of use", sorted(df["Purpose_Of_Use"].dropna().unique())
            )
        with col6:
            country = st.selectbox("Country", sorted(df["Country"].dropna().unique()))

        if st.button("Generate estimate", type="primary"):
            input_frame = pd.DataFrame([{
                "Study_Hours": study,
                "Age": age,
                "Avg_Daily_Usage_Hours": usage,
                "Daily_Unlocks": unlocks,
                "Physical_Activity_Hours": activity,
                "Sleep_Hours_Per_Night": sleep,
                "Stress_Level": stress,
                "Gender": gender,
                "Academic_Level": academic,
                "Most_Used_Platform": platform,
                "Purpose_Of_Use": purpose,
                "Country": country,
            }])[FEATURE_COLUMNS]
            estimate = float(model.predict(input_frame)[0])
            st.session_state["estimate"] = estimate

    with right:
        st.markdown("### Estimate")
        estimate = st.session_state.get("estimate")
        if estimate is None:
            st.info("Complete the form and generate an estimate.")
        else:
            st.metric("Mental health score", f"{estimate:.2f}")
            st.progress(min(max(estimate / 10, 0.0), 1.0))
            st.caption("The model output uses the dataset's score scale.")

    st.warning(
        "This tool does not provide mental-health screening, diagnosis, or care "
        "recommendations. Seek qualified support if a person is experiencing distress."
    )

with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Missing values", int(df.isna().sum().sum()))
    col4.metric("Duplicate rows removed", int(pd.read_csv(DATA_PATH).duplicated().sum()))

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df, x="Mental_Health_Score", nbins=30,
            title="Mental health score distribution",
        )
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.box(
            df,
            x="Stress_Level",
            y="Mental_Health_Score",
            category_orders={
                "Stress_Level": ["Low", "Medium", "High", "Very High"]
            },
            title="Score by stress level",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Dataset preview")
    st.dataframe(df.head(100), width="stretch")

with tab_explore:
    x_column = st.selectbox(
        "X-axis",
        [c for c in df.columns if c != "Mental_Health_Score"],
        index=list(df.columns).index("Avg_Daily_Usage_Hours"),
    )
    color_column = st.selectbox(
        "Color",
        ["None"] + [c for c in df.columns if df[c].nunique() <= 20],
    )
    numeric_columns = df.select_dtypes(include="number").columns
    if x_column in numeric_columns:
        fig = px.scatter(
            df,
            x=x_column,
            y="Mental_Health_Score",
            color=None if color_column == "None" else color_column,
            hover_data=["Age", "Country", "Stress_Level"],
            title=f"{x_column} vs mental health score",
        )
    else:
        fig = px.box(
            df,
            x=x_column,
            y="Mental_Health_Score",
            color=None if color_column == "None" else color_column,
            title=f"{x_column} vs mental health score",
        )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Numeric correlations")
    st.dataframe(df.select_dtypes(include="number").corr().round(2), width="stretch")

with tab_model:
    st.subheader("Held-out test metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{metrics['R2']:.3f}")
    m2.metric("MAE", f"{metrics['MAE']:.3f}")
    m3.metric("RMSE", f"{metrics['RMSE']:.3f}")
    st.caption("Metrics are from the 20% test split, but should be reproduced from a rerun.")

    st.subheader("Feature importance")
    forest = model.named_steps["random_forest"]
    preprocessor = model.named_steps["preprocessor"]
    encoded_names = preprocessor.get_feature_names_out()
    importances = pd.Series(
        forest.feature_importances_, index=encoded_names
    ).sort_values(ascending=False).head(20)
    fig = px.bar(
        importances,
        orientation="h",
        title="Random forest feature importances",
        labels={"value": "Importance", "index": "Feature"},
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Model and preprocessing")
    st.write(
        "Random Forest; median imputation for numeric features; "
        "most-frequent imputation for categorical features; ordinal encoding "
        "for stress; one-hot encoding for nominal features."
    )
