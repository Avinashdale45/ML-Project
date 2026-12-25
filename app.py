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
            RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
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
    page_title="Student Mental Health Score Explorer",
    page_icon="📊",
    layout="wide",
)

st.title("Student Mental Health Score Explorer")
st.caption(
    "An educational association model built from the project notebook. "
    "Predictions are estimates, not diagnoses or causal conclusions."
)

df = load_data()
model, X_train, X_test, y_train, y_test, metrics = train_or_load_model(df)

tab_predict, tab_overview, tab_explore, tab_model = st.tabs(
    ["Prediction", "Dataset Overview", "Data Explorer", "Model Insights"]
)

with tab_predict:
    st.subheader("Estimate a mental health score")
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
