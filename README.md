# Student Mental Health Score Explorer

An interactive Streamlit application for exploring relationships in student social-media usage and mental-health survey data, training/loading a Random Forest model, and generating educational score estimates.

Built with [Streamlit](https://streamlit.io/).

## Features

- **Prediction:** enter student and social-media usage values to generate a mental health score estimate.
- **Dataset Overview:** review dataset size, missing values, distributions, and a data preview.
- **Data Explorer:** visualize relationships between features and the mental health score.
- **Model Insights:** view test metrics and random forest feature importances.

This application provides educational estimates only. It is not a mental-health screening, diagnosis, or care tool.

## Project files

- `app.py` — Streamlit application.
- `Student Social Media And Mental Health Impact.csv` — source dataset.
- `Mental_Health_App_Pipeline.joblib` — application model pipeline, loaded or retrained by the app.
- `Mental_Health_Pipeline.joblib` — additional project model artifact.
- `ML_Project.ipynb` — supporting machine learning notebook.
- `requirements.txt` — Python dependencies.

## Requirements

- Python 3.10 or later is recommended.
- The packages listed in `requirements.txt`.

## Setup

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation, activate the environment another way or run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

```powershell
streamlit run app.py
```

The app will normally be available at [http://localhost:8501](http://localhost:8501).

## Model behavior

The app attempts to load `Mental_Health_App_Pipeline.joblib`. It validates the loaded model using the project dataset and falls back to training a new pipeline if loading or evaluation fails.

The training pipeline:

- median imputes and scales skewed/numeric features;
- most-frequent imputes ordinal and nominal features;
- ordinal encodes stress level;
- one-hot encodes nominal features;
- fits a Random Forest regressor.

Held-out test metrics are calculated from a 20% split with a fixed random seed.

## Notes

- Run the app from the project directory or by using the full path to `app.py`, so relative project files resolve correctly.
- Predictions are association-based estimates and should not be interpreted as causal or clinical conclusions.
