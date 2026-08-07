# 🎓 Predicting Student Mental Health Score from Social Media Usage

A regression project that predicts a student's **Mental Health Score** (continuous, ~3–10) from their social media habits, study time, sleep, physical activity, and stress level.

## 📊 Dataset

- **File:** `Student Social Media And Mental Health Impact.csv`
- **Size:** 5,000 students, 13 columns
- **Features:** demographics (Age, Gender, Country), platform usage (Avg. Daily Usage Hours, Most Used Platform, Daily Unlocks, Purpose of Use), lifestyle (Study Hours, Sleep Hours per Night, Physical Activity Hours), and Stress Level
- **Target:** `Mental_Health_Score`

## 🧠 Project Workflow

1. **Import Libraries** — numpy, pandas, matplotlib, seaborn, scikit-learn, joblib
2. **Load the Dataset** — read the CSV and get a first look at shape and structure
3. **Initial Inspection** — check nulls, duplicates, and summary statistics
4. **Exploratory Data Analysis (EDA)** — six focused plots:
   - Distribution of the target variable
   - Correlation heatmap
   - Stress Level vs Mental Health Score
   - Daily Usage Hours vs Mental Health Score
   - Sleep Hours vs Mental Health Score
   - Most Used Platform counts
   - Outlier detection via IQR
5. **Data Cleaning**
   - Drop duplicate rows
   - Clip invalid negative values in `Physical_Activity_Hours` to 0 (instead of dropping the row)
6. **Skewness Check** — identify which numeric columns need transformation
7. **Feature Engineering** — group the 111 unique `Country` values into the top 10 most frequent + "Other" to avoid high-cardinality one-hot encoding
8. **Encoding Strategy**
   - `Stress_Level` → Ordinal Encoding (preserves Low < Medium < High < Very High order)
   - `Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country` → One-Hot Encoding
9. **Train/Test Split** — 80/20 split, done *before* fitting preprocessing to avoid data leakage
10. **Preprocessing Pipeline** (`ColumnTransformer`)
    - Skewed numeric (`Study_Hours`) → impute → `log1p` → scale
    - Other numeric columns → impute → scale
    - Ordinal column → impute → ordinal encode
    - Nominal columns → impute → one-hot encode
11. **Model Pipeline** — preprocessing + model combined into a single `Pipeline` object
12. **Model Building**
    - Baseline: **Linear Regression**
    - **Random Forest Regressor** (default settings)
    - **Hyperparameter tuning** of the Random Forest via `RandomizedSearchCV`
13. **Model Evaluation** — R² Score, MAE, and RMSE compared across all three models
14. **Save the Model** — the full trained pipeline (preprocessing + model) is saved with `joblib` as `Mental_Health_Model.pkl`

## 📈 Evaluation Metrics

| Metric | What it means |
|---|---|
| **R² Score** | Share of variance in the target explained by the model (0 = useless, 1 = perfect) |
| **MAE** | Average absolute prediction error, in score points |
| **RMSE** | Similar to MAE, but penalizes large errors more heavily |

## 🛠️ Tech Stack

- Python, pandas, numpy
- matplotlib, seaborn (EDA/visualization)
- scikit-learn (preprocessing, modeling, tuning)
- joblib (model persistence)

## 📁 Output

- `Mental_Health_Model.pkl` — the complete, trained scikit-learn pipeline (preprocessing + Random Forest model), ready to load and call `.predict()` on raw input.

## 🚀 Next Steps (Part 2)

- Build a **FastAPI** backend with Pydantic request validation that loads the saved pipeline and exposes a `/predict` endpoint
- Connect a simple frontend
- Deploy both so this becomes a live, clickable demo

## ▶️ How to Run

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn joblib
   ```
2. Place `Student Social Media And Mental Health Impact.csv` in the project directory.
3. Open and run `ML_Project.ipynb` cell by cell (or as a script) in Jupyter/Colab.
4. The trained pipeline will be saved as `Mental_Health_Model.pkl`.
