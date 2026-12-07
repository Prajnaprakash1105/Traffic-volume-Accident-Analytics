# Predicting Traffic Volume and Accident Counts

An end-to-end Machine Learning and interactive analytics project built with **Python**, **Scikit-learn**, **Pandas**, **Plotly**, **Joblib**, and **Streamlit**.

## Project Structure

```text
traffic_prediction/
├── .streamlit/
│   └── config.toml          # Dark navy theme configuration
├── assets/                  # Generated Matplotlib/Seaborn evaluation figures
├── data/                    # Downloaded real-world (or synthetic fallback) CSVs & metadata
├── models/                  # Serialized Joblib pipelines & training_summary.json
├── utils/
│   ├── __init__.py
│   ├── charts.py            # Interactive Plotly chart builders
│   ├── data_loader.py       # Real-world dataset downloader + synthetic fallback
│   └── styles.py            # Dark-theme CSS & KPI card components
├── app.py                   # Streamlit dashboard application
├── preprocessing.py         # Cleaning, feature engineering, and leakage-safe pipelines
├── train_models.py          # Model training, evaluation, and Joblib persistence
├── requirements.txt         # Python dependencies
└── README.md                # Setup and usage instructions
```

## Datasets

1. **Traffic Volume (Regression):**
   - **Metro Interstate Traffic Volume** (UCI Machine Learning Repository, Station 301 on I-94 between Minneapolis and St. Paul).
   - Features: `date_time`, `holiday`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `traffic_volume`.
2. **Traffic Accidents (Classification & Counts):**
   - **UK DfT Road Safety Accidents** (Public GitHub mirror of UK Department for Transport crash records, 13,962 records).
   - Features: `crash_date`, `weather_condition`, `lighting_condition`, `roadway_surface_cond`, `posted_speed_limit`, `traffic_control_device`, `road_type`, `num_units`, `casualties_total`, `accident_severity_code`.

> **Fallback Notice:** If internet access is unavailable during data download, `utils/data_loader.py` generates a clearly labeled synthetic fallback dataset and records `"is_synthetic": true` in `data/dataset_metadata.json` and on the dashboard header.

## Data Processing & Leakage Prevention

- **Duplicate Removal:** Deduplicates hourly timestamps (`date_time`) and crash record IDs (`crash_record_id`).
- **Outlier & Anomaly Handling:** Converts Kelvin temperatures to Celsius, flags physically impossible temperatures/precipitation spikes as missing, and applies a training-split-fitted `IQROutlierClipper` inside each scikit-learn `Pipeline`.
- **Feature Engineering:** Extracts `hour`, `day`, `month`, `weekday`, `is_weekend`, `season`, `is_rush_hour`, `is_night`, `is_holiday`, and cyclical encodings (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`).
- **Train/Test Splitting:**
  - Traffic Volume: Chronological 80/20 split (no future leakage).
  - Accident Risk: Stratified 80/20 split.

## Machine Learning Models

- **Regression (Traffic Volume):**
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - Metrics: `MAE`, `MSE`, `RMSE`, `R²`
- **Classification (Accident Injury Risk):**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
  - Metrics: `Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`, Confusion Matrix

## Setup & Running Locally

```powershell
# 1. Navigate to the project folder
cd C:\Users\DELTA\.gemini\antigravity\scratch\traffic_prediction

# 2. Create and activate virtual environment (if not already created)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download datasets, train all 6 models, and save artifacts
python train_models.py

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

## Disclaimer

Accident risk probabilities and labels are statistical machine learning estimates derived from historical crash data—they are **not guaranteed forecasts**.
