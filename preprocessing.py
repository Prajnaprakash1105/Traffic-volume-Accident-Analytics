"""Data cleaning, outlier handling, feature engineering, and leakage-safe preprocessing pipelines."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

TRAFFIC_NUMERIC_FEATURES = [
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour",
    "day",
    "month",
    "weekday",
    "is_weekend",
    "is_holiday",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

TRAFFIC_CATEGORICAL_FEATURES = ["weather_main", "season"]

ACCIDENT_NUMERIC_FEATURES = [
    "posted_speed_limit",
    "num_units",
    "hour",
    "day",
    "month",
    "weekday",
    "is_weekend",
    "is_night",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

ACCIDENT_CATEGORICAL_FEATURES = [
    "weather_condition",
    "lighting_condition",
    "roadway_surface_cond",
    "traffic_control_device",
    "road_type",
    "season",
]


class IQROutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric feature outliers using IQR bounds fitted strictly on training data."""

    def __init__(self, factor: float = 3.0) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> "IQROutlierClipper":
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        # Avoid collapsing binary/zero-IQR columns
        non_zero_iqr = iqr > 1e-9
        self.lower_bounds_ = np.where(non_zero_iqr, q1 - self.factor * iqr, -np.inf)
        self.upper_bounds_ = np.where(non_zero_iqr, q3 + self.factor * iqr, np.inf)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def get_season(month: int) -> str:
    """Map calendar month (1-12) to meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Fall"


def _add_cyclical_and_calendar_features(df: pd.DataFrame, dt_series: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = dt_series.dt.hour.astype(int)
    out["day"] = dt_series.dt.day.astype(int)
    out["month"] = dt_series.dt.month.astype(int)
    out["weekday"] = dt_series.dt.day_of_week.astype(int)
    out["weekday_name"] = out["weekday"].map(lambda i: WEEKDAY_NAMES[i])
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["season"] = out["month"].map(get_season)
    out["is_rush_hour"] = (
        ((out["hour"].between(7, 9)) | (out["hour"].between(16, 18))) & (out["is_weekend"] == 0)
    ).astype(int)
    out["is_night"] = ((out["hour"] >= 20) | (out["hour"] <= 5)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)
    return out


def clean_and_engineer_traffic_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw traffic volume data and extract temporal and weather features."""
    initial_rows = int(len(df))
    missing_before = int(df.isna().sum().sum())

    work = df.copy()
    work["date_time"] = pd.to_datetime(work["date_time"], errors="coerce")
    work = work.dropna(subset=["date_time", "traffic_volume"]).copy()

    # Remove exact duplicates and duplicate hourly timestamps
    before_dedup = len(work)
    work = work.sort_values("date_time").drop_duplicates(subset=["date_time"], keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(work))

    # Holiday cleaning
    work["holiday"] = work["holiday"].fillna("None").astype(str).str.strip()
    work.loc[work["holiday"] == "", "holiday"] = "None"
    work["is_holiday"] = (work["holiday"].str.lower() != "none").astype(int)

    # Temperature: convert Kelvin to Celsius when values are in Kelvin scale
    temp_num = pd.to_numeric(work["temp"], errors="coerce")
    temp_c = np.where(temp_num > 150.0, temp_num - 273.15, temp_num)
    temp_c = pd.Series(temp_c, index=work.index)
    invalid_temp_mask = (temp_c < -50.0) | (temp_c > 55.0)
    invalid_temp_count = int(invalid_temp_mask.sum())
    temp_c[invalid_temp_mask] = np.nan
    work["temp_c"] = temp_c

    # Precipitation and cloud cover sanity checks
    work["rain_1h"] = pd.to_numeric(work["rain_1h"], errors="coerce").clip(lower=0.0)
    rain_outlier_mask = work["rain_1h"] > 200.0
    rain_outliers = int(rain_outlier_mask.sum())
    work.loc[rain_outlier_mask, "rain_1h"] = np.nan

    work["snow_1h"] = pd.to_numeric(work["snow_1h"], errors="coerce").clip(lower=0.0)
    snow_outlier_mask = work["snow_1h"] > 100.0
    work.loc[snow_outlier_mask, "snow_1h"] = np.nan

    work["clouds_all"] = pd.to_numeric(work["clouds_all"], errors="coerce").clip(lower=0.0, upper=100.0)
    work["weather_main"] = work["weather_main"].fillna("Unknown").astype(str).str.strip()
    work["traffic_volume"] = pd.to_numeric(work["traffic_volume"], errors="coerce").clip(lower=0.0)

    work = _add_cyclical_and_calendar_features(work, work["date_time"])

    report = {
        "initial_rows": initial_rows,
        "final_rows": int(len(work)),
        "duplicates_removed": duplicates_removed,
        "missing_cells_raw": missing_before,
        "temp_anomalies_flagged": invalid_temp_count,
        "rain_outliers_flagged": rain_outliers,
        "date_min": str(work["date_time"].min()),
        "date_max": str(work["date_time"].max()),
    }
    return work, report


def clean_and_engineer_accident_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw crash records and engineer environmental, temporal, and target features."""
    initial_rows = int(len(df))
    missing_before = int(df.isna().sum().sum())

    work = df.copy()
    work["crash_date"] = pd.to_datetime(work["crash_date"], errors="coerce")
    work = work.dropna(subset=["crash_date"]).copy()

    before_dedup = len(work)
    if "crash_record_id" in work.columns:
        work = work.drop_duplicates(subset=["crash_record_id"], keep="first")
    else:
        work = work.drop_duplicates()
    work = work.sort_values("crash_date").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(work))

    # Numeric environmental fields
    speed = pd.to_numeric(work.get("posted_speed_limit"), errors="coerce")
    speed_outlier_mask = (speed <= 0) | (speed > 80)
    speed_anomalies = int(speed_outlier_mask.sum())
    speed[speed_outlier_mask] = np.nan
    work["posted_speed_limit"] = speed

    units = pd.to_numeric(work.get("num_units"), errors="coerce")
    units_outlier_mask = (units <= 0) | (units > 20)
    units[units_outlier_mask] = np.nan
    work["num_units"] = units

    casualties = pd.to_numeric(work.get("casualties_total"), errors="coerce")
    work["casualties_total"] = casualties.fillna(1.0).clip(lower=0.0)

    # Categorical normalization
    for col in [
        "weather_condition",
        "lighting_condition",
        "roadway_surface_cond",
        "traffic_control_device",
        "road_type",
    ]:
        if col not in work.columns:
            work[col] = "Unknown"
        work[col] = (
            work[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "NaN": "Unknown"})
        )

    # Target: severe_risk (1 = Fatal or Serious accident [severity 1 or 2], 0 = Slight accident [severity 3])
    sev_code = pd.to_numeric(work.get("accident_severity_code"), errors="coerce")
    work = work[sev_code.notna()].copy()
    work["accident_severity_code"] = sev_code.loc[work.index].astype(int)
    work["severe_risk"] = work["accident_severity_code"].isin([1, 2]).astype(int)

    work = _add_cyclical_and_calendar_features(work, work["crash_date"])

    report = {
        "initial_rows": initial_rows,
        "final_rows": int(len(work)),
        "duplicates_removed": duplicates_removed,
        "missing_cells_raw": missing_before,
        "speed_anomalies_flagged": speed_anomalies,
        "severe_accident_rate_pct": round(float(work["severe_risk"].mean() * 100.0), 2),
        "total_casualties": int(work["casualties_total"].sum()),
        "date_min": str(work["crash_date"].min()),
        "date_max": str(work["crash_date"].max()),
    }
    return work, report


def build_traffic_preprocessor() -> ColumnTransformer:
    """Build leakage-safe preprocessing pipeline for traffic volume regression."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_clipper", IQROutlierClipper(factor=3.0)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, TRAFFIC_NUMERIC_FEATURES),
            ("cat", categorical_pipe, TRAFFIC_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_accident_preprocessor() -> ColumnTransformer:
    """Build leakage-safe preprocessing pipeline for accident injury-risk classification."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_clipper", IQROutlierClipper(factor=3.0)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    min_frequency=0.01,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, ACCIDENT_NUMERIC_FEATURES),
            ("cat", categorical_pipe, ACCIDENT_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_traffic_input_df(
    dt: pd.Timestamp,
    temp_c: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: int,
    weather_main: str,
    is_holiday: bool,
) -> pd.DataFrame:
    """Build a single-row DataFrame matching TRAFFIC_NUMERIC_FEATURES + TRAFFIC_CATEGORICAL_FEATURES."""
    hour = int(dt.hour)
    month = int(dt.month)
    weekday = int(dt.day_of_week)
    is_weekend = int(weekday >= 5)
    is_rush = int((7 <= hour <= 9 or 16 <= hour <= 18) and is_weekend == 0)

    row = {
        "temp_c": float(temp_c),
        "rain_1h": float(rain_1h),
        "snow_1h": float(snow_1h),
        "clouds_all": float(clouds_all),
        "hour": hour,
        "day": int(dt.day),
        "month": month,
        "weekday": weekday,
        "is_weekend": is_weekend,
        "is_holiday": int(is_holiday),
        "is_rush_hour": is_rush,
        "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
        "month_sin": float(np.sin(2 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * (month - 1) / 12.0)),
        "weather_main": str(weather_main).strip(),
        "season": get_season(month),
    }
    return pd.DataFrame([row])


def build_accident_input_df(
    dt: pd.Timestamp,
    posted_speed_limit: int,
    num_units: int,
    weather_condition: str,
    lighting_condition: str,
    roadway_surface_cond: str,
    traffic_control_device: str,
    road_type: str = "Single carriageway",
) -> pd.DataFrame:
    """Build a single-row DataFrame matching ACCIDENT_NUMERIC_FEATURES + ACCIDENT_CATEGORICAL_FEATURES."""
    hour = int(dt.hour)
    month = int(dt.month)
    weekday = int(dt.day_of_week)
    is_weekend = int(weekday >= 5)
    is_rush = int((7 <= hour <= 9 or 16 <= hour <= 18) and is_weekend == 0)
    is_night = int(hour >= 20 or hour <= 5)

    row = {
        "posted_speed_limit": float(posted_speed_limit),
        "num_units": float(num_units),
        "hour": hour,
        "day": int(dt.day),
        "month": month,
        "weekday": weekday,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "is_rush_hour": is_rush,
        "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
        "month_sin": float(np.sin(2 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * (month - 1) / 12.0)),
        "weather_condition": str(weather_condition).strip(),
        "lighting_condition": str(lighting_condition).strip(),
        "roadway_surface_cond": str(roadway_surface_cond).strip(),
        "traffic_control_device": str(traffic_control_device).strip(),
        "road_type": str(road_type).strip(),
        "season": get_season(month),
    }
    return pd.DataFrame([row])
