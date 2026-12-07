"""Dataset download, caching, and synthetic fallback utilities."""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
METADATA_PATH = DATA_DIR / "dataset_metadata.json"

TRAFFIC_CSV_PATH = DATA_DIR / "metro_traffic_volume.csv"
ACCIDENT_CSV_PATH = DATA_DIR / "road_accidents.csv"

UCI_TRAFFIC_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00492/Metro_Interstate_Traffic_Volume.csv.gz",
    "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip",
]

UK_ACCIDENTS_URL = (
    "https://raw.githubusercontent.com/spandana-moha/"
    "road-accident-severity-predictor/main/Accident.csv"
)


def _load_metadata() -> Dict[str, Any]:
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_metadata(meta: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _download_traffic_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Download the real-world Metro Interstate Traffic Volume dataset from UCI."""
    last_err: Exception | None = None
    for url in UCI_TRAFFIC_URLS:
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            if url.endswith(".gz"):
                with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
                    df = pd.read_csv(gz)
            elif url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = [n for n in zf.namelist() if n.endswith(".csv") or n.endswith(".csv.gz")]
                    if not csv_names:
                        raise ValueError("No CSV found in UCI zip archive.")
                    name = csv_names[0]
                    with zf.open(name) as inner:
                        if name.endswith(".gz"):
                            with gzip.GzipFile(fileobj=inner) as gz:
                                df = pd.read_csv(gz)
                        else:
                            df = pd.read_csv(inner)
            else:
                df = pd.read_csv(io.BytesIO(resp.content))

            if len(df) < 1000 or "traffic_volume" not in df.columns:
                raise ValueError("Downloaded traffic file did not match expected schema.")

            df.to_csv(TRAFFIC_CSV_PATH, index=False)
            meta = {
                "dataset_name": "Metro Interstate Traffic Volume (UCI ML Repository)",
                "source_type": "real_world",
                "is_synthetic": False,
                "source_url": url,
                "rows": int(len(df)),
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            return df, meta
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Failed to download UCI traffic dataset: {last_err}")


def _download_accident_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Download real-world UK DfT Road Safety Accidents dataset and normalize schema."""
    resp = requests.get(UK_ACCIDENTS_URL, timeout=60)
    resp.raise_for_status()
    raw = pd.read_csv(io.BytesIO(resp.content), low_memory=False)
    required = {"Accident_Index", "Accident_Severity", "Date", "Time", "Weather_Conditions"}
    if len(raw) < 1000 or not required.issubset(set(raw.columns)):
        raise ValueError("Downloaded accident CSV did not match expected UK DfT schema.")

    crash_dt_str = raw["Date"].astype(str).str.strip() + " " + raw["Time"].fillna("12:00").astype(str).str.strip()
    df = pd.DataFrame(
        {
            "crash_record_id": raw["Accident_Index"].astype(str),
            "crash_date": pd.to_datetime(crash_dt_str, format="%d/%m/%Y %H:%M", errors="coerce"),
            "posted_speed_limit": pd.to_numeric(raw["Speed_limit"], errors="coerce"),
            "num_units": pd.to_numeric(raw["Number_of_Vehicles"], errors="coerce"),
            "casualties_total": pd.to_numeric(raw["Number_of_Casualties"], errors="coerce"),
            "weather_condition": raw["Weather_Conditions"],
            "lighting_condition": raw["Light_Conditions"],
            "roadway_surface_cond": raw["Road_Surface_Conditions"],
            "traffic_control_device": raw["Junction_Control"].fillna("Uncontrolled / Not at Junction"),
            "road_type": raw["Road_Type"],
            "urban_or_rural": raw["Urban_or_Rural_Area"],
            "accident_severity_code": pd.to_numeric(raw["Accident_Severity"], errors="coerce"),
        }
    )
    df.to_csv(ACCIDENT_CSV_PATH, index=False)
    meta = {
        "dataset_name": "UK DfT Road Safety Accidents (Public Mirror)",
        "source_type": "real_world",
        "is_synthetic": False,
        "source_url": UK_ACCIDENTS_URL,
        "rows": int(len(df)),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, meta


def _generate_synthetic_traffic(n_rows: int = 12000, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate a clearly labeled synthetic fallback dataset for traffic volume."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_rows, freq="h")
    hours = dates.hour
    weekdays = dates.dayofweek
    months = dates.month

    is_weekend = (weekdays >= 5).astype(int)
    rush_morning = np.exp(-0.5 * ((hours - 8) / 1.8) ** 2) * 3200 * (1 - 0.55 * is_weekend)
    rush_evening = np.exp(-0.5 * ((hours - 17) / 2.1) ** 2) * 3600 * (1 - 0.45 * is_weekend)
    midday = np.exp(-0.5 * ((hours - 13) / 3.5) ** 2) * 2100
    base = 450 + rush_morning + rush_evening + midday

    seasonal_temp = 278 + 16 * np.sin((months - 4) * np.pi / 6) + rng.normal(0, 3.5, n_rows)
    weather_choices = ["Clear", "Clouds", "Rain", "Snow", "Mist", "Fog"]
    weather_probs = [0.35, 0.32, 0.14, 0.06, 0.08, 0.05]
    weather_main = rng.choice(weather_choices, size=n_rows, p=weather_probs)
    rain_1h = np.where(weather_main == "Rain", rng.exponential(2.0, n_rows), 0.0)
    snow_1h = np.where(weather_main == "Snow", rng.exponential(1.2, n_rows), 0.0)
    clouds_all = np.clip(
        np.where(weather_main == "Clear", rng.normal(10, 8, n_rows), rng.normal(75, 20, n_rows)),
        0,
        100,
    ).astype(int)

    weather_penalty = np.where(weather_main == "Snow", -750, np.where(weather_main == "Rain", -350, 0))
    volume = np.clip(base + weather_penalty + rng.normal(0, 260, n_rows), 100, 7200).astype(int)

    df = pd.DataFrame(
        {
            "holiday": "None",
            "temp": np.round(seasonal_temp, 2),
            "rain_1h": np.round(rain_1h, 2),
            "snow_1h": np.round(snow_1h, 2),
            "clouds_all": clouds_all,
            "weather_main": weather_main,
            "weather_description": weather_main.astype(str),
            "date_time": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "traffic_volume": volume,
        }
    )
    df.to_csv(TRAFFIC_CSV_PATH, index=False)
    meta = {
        "dataset_name": "Synthetic Fallback Traffic Volume Dataset",
        "source_type": "synthetic_fallback",
        "is_synthetic": True,
        "source_url": None,
        "rows": int(len(df)),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, meta


def _generate_synthetic_accidents(n_rows: int = 12000, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate a clearly labeled synthetic fallback dataset for traffic accidents."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_rows, freq="2h")
    hours = dates.hour
    weather = rng.choice(
        ["Fine without high winds", "Raining without high winds", "Snowing without high winds", "Fog or mist"],
        size=n_rows,
        p=[0.76, 0.16, 0.05, 0.03],
    )
    lighting = np.where(
        (hours >= 6) & (hours <= 18),
        "Daylight: Street light present",
        rng.choice(["Darkness: Street lights present and lit", "Darkness: No street lighting"], size=n_rows, p=[0.85, 0.15]),
    )
    surface = np.where(
        weather == "Raining without high winds",
        "Wet/Damp",
        np.where(weather == "Snowing without high winds", "Snow", "Dry"),
    )
    speed_limit = rng.choice([20, 30, 40, 50, 60, 70], size=n_rows, p=[0.1, 0.55, 0.15, 0.1, 0.06, 0.04])
    num_units = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.22, 0.62, 0.12, 0.04])
    traffic_ctrl = rng.choice(
        ["Uncontrolled / Not at Junction", "Giveway or uncontrolled", "Automatic traffic signal"],
        size=n_rows,
        p=[0.45, 0.35, 0.20],
    )
    road_type = rng.choice(["Single carriageway", "Dual carriageway", "Roundabout"], size=n_rows, p=[0.72, 0.18, 0.10])

    risk_logit = (
        -2.3
        + 0.03 * (speed_limit - 30)
        + 0.45 * (weather != "Fine without high winds").astype(float)
        + 0.50 * (lighting == "Darkness: No street lighting").astype(float)
        + 0.30 * (surface != "Dry").astype(float)
        + 0.25 * ((hours >= 22) | (hours <= 4)).astype(float)
    )
    prob_severe = 1 / (1 + np.exp(-risk_logit))
    is_severe = rng.binomial(1, prob_severe)
    severity_code = np.where(is_severe == 1, 2, 3)

    df = pd.DataFrame(
        {
            "crash_record_id": [f"SYN-{i:06d}" for i in range(n_rows)],
            "crash_date": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "posted_speed_limit": speed_limit,
            "num_units": num_units,
            "casualties_total": np.where(is_severe == 1, rng.choice([1, 2, 3], size=n_rows, p=[0.7, 0.2, 0.1]), 1),
            "weather_condition": weather,
            "lighting_condition": lighting,
            "roadway_surface_cond": surface,
            "traffic_control_device": traffic_ctrl,
            "road_type": road_type,
            "urban_or_rural": np.where(speed_limit >= 50, 2, 1),
            "accident_severity_code": severity_code,
        }
    )
    df.to_csv(ACCIDENT_CSV_PATH, index=False)
    meta = {
        "dataset_name": "Synthetic Fallback Traffic Accident Dataset",
        "source_type": "synthetic_fallback",
        "is_synthetic": True,
        "source_url": None,
        "rows": int(len(df)),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, meta


def load_or_download_datasets(force_download: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load local datasets or download real-world datasets (falling back to synthetic if offline)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata = _load_metadata()

    if not force_download and TRAFFIC_CSV_PATH.exists() and "traffic" in metadata:
        traffic_df = pd.read_csv(TRAFFIC_CSV_PATH, low_memory=False)
    else:
        try:
            traffic_df, t_meta = _download_traffic_dataset()
        except Exception as exc:
            traffic_df, t_meta = _generate_synthetic_traffic()
            t_meta["fallback_reason"] = str(exc)
        metadata["traffic"] = t_meta

    if not force_download and ACCIDENT_CSV_PATH.exists() and "accidents" in metadata:
        accident_df = pd.read_csv(ACCIDENT_CSV_PATH, low_memory=False)
    else:
        try:
            accident_df, a_meta = _download_accident_dataset()
        except Exception as exc:
            accident_df, a_meta = _generate_synthetic_accidents()
            a_meta["fallback_reason"] = str(exc)
        metadata["accidents"] = a_meta

    _save_metadata(metadata)
    return traffic_df, accident_df, metadata
