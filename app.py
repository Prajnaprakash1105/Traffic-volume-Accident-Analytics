"""Streamlit Dark-Theme Dashboard for Predicting Traffic Volume and Accident Counts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocessing import (
    build_accident_input_df,
    build_traffic_input_df,
    clean_and_engineer_accident_features,
    clean_and_engineer_traffic_features,
)
from utils.charts import (
    chart_actual_vs_predicted,
    chart_confusion_matrix,
    chart_daily_trends,
    chart_feature_importance,
    chart_hourly_accidents,
    chart_hourly_traffic,
    chart_monthly_trends,
    chart_weather_impact_accidents,
    chart_weather_impact_traffic,
)
from utils.data_loader import load_or_download_datasets
from utils.styles import inject_theme, render_kpi_card

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SUMMARY_PATH = MODELS_DIR / "training_summary.json"

st.set_page_config(
    page_title="Traffic Volume & Accident Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_data(show_spinner="Loading and preparing datasets...")
def get_cleaned_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    raw_traffic, raw_accidents, metadata = load_or_download_datasets(force_download=False)
    traffic_clean, _ = clean_and_engineer_traffic_features(raw_traffic)
    accident_clean, _ = clean_and_engineer_accident_features(raw_accidents)
    return traffic_clean, accident_clean, metadata


@st.cache_data(show_spinner=False)
def load_training_summary() -> Dict[str, Any] | None:
    if not SUMMARY_PATH.exists():
        return None
    try:
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_trained_model(model_filename: str) -> Any:
    path = MODELS_DIR / model_filename
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def render_source_badge(meta: Dict[str, Any], label_prefix: str) -> str:
    is_synth = bool(meta.get("is_synthetic", False))
    badge_cls = "source-badge-synth" if is_synth else "source-badge-real"
    badge_txt = "SYNTHETIC FALLBACK" if is_synth else "REAL-WORLD DATASET"
    name = meta.get("dataset_name", "Unknown Dataset")
    return f"<span class='{badge_cls}'>{badge_txt}</span> <strong>{label_prefix}:</strong> {name}"


def _traffic_congestion_label(volume: float) -> Tuple[str, str]:
    if volume < 1500:
        return "Free Flow / Low", "#10B981"
    if volume < 3500:
        return "Moderate Traffic", "#38BDF8"
    if volume < 5000:
        return "Heavy Congestion", "#F59E0B"
    return "Peak Saturation", "#FB7185"


def render_overview_page(
    traffic_df: pd.DataFrame,
    accident_df: pd.DataFrame,
    summary: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    t_meta = metadata.get("traffic", {})
    a_meta = metadata.get("accidents", {})

    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">Predicting Traffic Volume and Accident Counts</div>
            <p class="hero-subtitle">
                End-to-end machine learning analytics platform combining hourly highway traffic volume forecasting
                with crash injury-risk classification across temporal, weather, and roadway conditions.
            </p>
            <div style="margin-top: 0.75rem; font-size: 0.85rem; color: #CBD5E1; line-height: 1.7;">
                {render_source_badge(t_meta, "Traffic Data")}<br/>
                {render_source_badge(a_meta, "Accident Data")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_reg_name = summary["regression"]["split"]["best_model"]
    best_reg_r2 = summary["regression"]["models"][best_reg_name]["metrics"]["R2"]
    best_clf_name = summary["classification"]["split"]["best_model"]
    best_clf_auc = summary["classification"]["models"][best_clf_name]["metrics"]["ROC_AUC"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Traffic Observations",
            f"{len(traffic_df):,}",
            f"Avg Volume: {traffic_df['traffic_volume'].mean():,.0f} veh/hr",
            accent="#00D4FF",
        )
    with c2:
        render_kpi_card(
            "Accident Records",
            f"{len(accident_df):,}",
            f"Total Casualties Logged: {int(accident_df['casualties_total'].sum()):,}",
            accent="#38BDF8",
        )
    with c3:
        severe_pct = accident_df["severe_risk"].mean() * 100.0
        render_kpi_card(
            "Serious / Fatal Share",
            f"{severe_pct:.1f}%",
            f"Best Classifier ROC-AUC: {best_clf_auc:.3f}" if best_clf_auc else best_clf_name,
            accent="#FB7185",
        )
    with c4:
        render_kpi_card(
            "Best Volume Model (R²)",
            f"{best_reg_r2:.4f}",
            f"{best_reg_name}",
            accent="#10B981",
        )

    st.markdown(
        """
        <div class="info-banner">
            <strong>Pipeline Summary:</strong> Raw datasets undergo duplicate removal, sensor-anomaly filtering,
            cyclical temporal feature engineering (hour, weekday, month, season, rush-hour, holiday), and
            leakage-safe preprocessing (median imputation, training-split IQR outlier clipping, standard scaling,
            and one-hot encoding inside scikit-learn Pipelines).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(chart_hourly_traffic(traffic_df), width="stretch")
    with col_right:
        st.plotly_chart(chart_hourly_accidents(accident_df), width="stretch")

    st.plotly_chart(chart_daily_trends(traffic_df, accident_df), width="stretch")


def render_traffic_prediction_page(traffic_df: pd.DataFrame, summary: Dict[str, Any]) -> None:
    st.subheader("Traffic Volume Prediction (Regression)")
    st.caption("Generate real-time hourly traffic volume estimates using trained scikit-learn regression pipelines.")

    reg_models = summary["regression"]["models"]
    model_names = list(reg_models.keys())
    default_idx = model_names.index(summary["regression"]["split"]["best_model"])
    weather_options = summary["ui_options"]["traffic_weather_main"]

    with st.form("traffic_predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_model = st.selectbox("Regression Model", model_names, index=default_idx)
            pred_date = st.date_input("Date", value=date(2026, 6, 15))
            pred_hour = st.slider("Hour of Day", min_value=0, max_value=23, value=8)
        with c2:
            weather_main = st.selectbox("Weather Condition", weather_options, index=0)
            temp_c = st.slider("Temperature (°C)", min_value=-30.0, max_value=45.0, value=18.0, step=0.5)
            clouds_all = st.slider("Cloud Cover (%)", min_value=0, max_value=100, value=25)
        with c3:
            rain_1h = st.number_input("Rain (mm / hr)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            snow_1h = st.number_input("Snow (mm / hr)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
            is_holiday = st.checkbox("Public Holiday", value=False)

        submitted = st.form_submit_button("Predict Traffic Volume", type="primary")

    try:
        model_file = reg_models[selected_model]["model_file"]
        pipeline = load_trained_model(model_file)
    except Exception as exc:
        st.error(f"Could not load regression model '{selected_model}': {exc}")
        return

    dt = pd.Timestamp(year=pred_date.year, month=pred_date.month, day=pred_date.day, hour=pred_hour)
    input_df = build_traffic_input_df(
        dt=dt,
        temp_c=temp_c,
        rain_1h=rain_1h,
        snow_1h=snow_1h,
        clouds_all=clouds_all,
        weather_main=weather_main,
        is_holiday=is_holiday,
    )
    pred_vol = float(np.clip(pipeline.predict(input_df)[0], 0.0, None))
    tier, tier_color = _traffic_congestion_label(pred_vol)

    # Historical reference for same hour & weekend/weekday
    is_wknd = int(dt.day_of_week >= 5)
    ref_slice = traffic_df[(traffic_df["hour"] == pred_hour) & (traffic_df["is_weekend"] == is_wknd)]
    hist_avg = float(ref_slice["traffic_volume"].mean()) if len(ref_slice) > 0 else float(traffic_df["traffic_volume"].mean())

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Predicted Traffic Volume",
            f"{pred_vol:,.0f} veh/hr",
            f"Model: {selected_model}",
            accent="#00D4FF",
        )
    with k2:
        render_kpi_card(
            "Estimated Traffic Regime",
            tier,
            f"Hour {pred_hour:02d}:00 | {'Weekend' if is_wknd else 'Weekday'}",
            accent=tier_color,
        )
    with k3:
        delta = pred_vol - hist_avg
        render_kpi_card(
            "Historical Reference Mean",
            f"{hist_avg:,.0f} veh/hr",
            f"Difference vs Mean: {delta:+,.0f} veh/hr",
            accent="#38BDF8",
        )

    # 24-hour model profile under selected conditions
    hours = list(range(24))
    batch_rows = pd.concat(
        [
            build_traffic_input_df(
                dt=pd.Timestamp(year=pred_date.year, month=pred_date.month, day=pred_date.day, hour=h),
                temp_c=temp_c,
                rain_1h=rain_1h,
                snow_1h=snow_1h,
                clouds_all=clouds_all,
                weather_main=weather_main,
                is_holiday=is_holiday,
            )
            for h in hours
        ],
        ignore_index=True,
    )
    hourly_preds = np.clip(pipeline.predict(batch_rows), 0.0, None)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=hourly_preds,
            mode="lines+markers",
            name="Predicted 24h Curve",
            line=dict(color="#00D4FF", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pred_hour],
            y=[pred_vol],
            mode="markers",
            name="Selected Hour",
            marker=dict(color="#F59E0B", size=12, line=dict(color="#FFFFFF", width=1.5)),
        )
    )
    fig.update_layout(
        title=f"24-Hour Model Forecast Profile ({pred_date.strftime('%A, %b %d, %Y')} — {weather_main})",
        paper_bgcolor="#0A1120",
        plot_bgcolor="#111C33",
        font=dict(color="#E6EDF7"),
        height=360,
        xaxis=dict(title="Hour of Day", dtick=2, gridcolor="#1E2D4A"),
        yaxis=dict(title="Predicted Traffic Volume (veh/hr)", gridcolor="#1E2D4A"),
    )
    st.plotly_chart(fig, width="stretch")

    if submitted:
        st.success(f"Prediction generated using `{selected_model}` (Test R² = {reg_models[selected_model]['metrics']['R2']:.4f}).")


def render_accident_prediction_page(accident_df: pd.DataFrame, summary: Dict[str, Any]) -> None:
    st.subheader("Accident Risk Prediction (Classification)")
    st.markdown(
        """
        <div class="disclaimer-banner">
            <strong>Important Model Disclaimer:</strong> Accident risk probabilities and class labels shown below are
            statistical machine learning estimates learned from historical crash records. They are <strong>not guaranteed
            forecasts</strong> and should not be used as safety-critical or operational guarantees.
        </div>
        """,
        unsafe_allow_html=True,
    )

    clf_models = summary["classification"]["models"]
    model_names = list(clf_models.keys())
    default_idx = model_names.index(summary["classification"]["split"]["best_model"])

    opts = summary["ui_options"]

    with st.form("accident_predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_model = st.selectbox("Classification Model", model_names, index=default_idx)
            pred_date = st.date_input("Date", value=date(2026, 6, 15), key="acc_date")
            pred_hour = st.slider("Hour of Day", min_value=0, max_value=23, value=18, key="acc_hour")
        with c2:
            weather_cond = st.selectbox("Weather Condition", opts["accident_weather"], index=0)
            lighting_cond = st.selectbox("Lighting Condition", opts["accident_lighting"], index=0)
            surface_cond = st.selectbox("Roadway Surface", opts["accident_surface"], index=0)
        with c3:
            control_dev = st.selectbox("Traffic Control Device", opts["accident_control"], index=0)
            road_type = st.selectbox("Road Type", opts.get("accident_road_type", ["Single carriageway"]), index=0)
            speed_limit = st.slider("Posted Speed Limit (mph)", min_value=20, max_value=70, value=30, step=10)
            num_units = st.slider("Vehicles / Units Involved", min_value=1, max_value=6, value=2)

        submitted = st.form_submit_button("Estimate Accident Risk", type="primary")

    try:
        model_file = clf_models[selected_model]["model_file"]
        pipeline = load_trained_model(model_file)
    except Exception as exc:
        st.error(f"Could not load classification model '{selected_model}': {exc}")
        return

    dt = pd.Timestamp(year=pred_date.year, month=pred_date.month, day=pred_date.day, hour=pred_hour)
    input_df = build_accident_input_df(
        dt=dt,
        posted_speed_limit=speed_limit,
        num_units=num_units,
        weather_condition=weather_cond,
        lighting_condition=lighting_cond,
        roadway_surface_cond=surface_cond,
        traffic_control_device=control_dev,
        road_type=road_type,
    )

    pred_class = int(pipeline.predict(input_df)[0])
    if hasattr(pipeline, "predict_proba"):
        risk_prob = float(pipeline.predict_proba(input_df)[0, 1]) * 100.0
    else:
        risk_prob = float(pred_class * 100.0)

    if risk_prob >= 60.0:
        tier_label, tier_color = "High Model-Estimated Risk", "#FB7185"
    elif risk_prob >= 40.0:
        tier_label, tier_color = "Moderate / Elevated Risk", "#F59E0B"
    else:
        tier_label, tier_color = "Lower Model-Estimated Risk", "#10B981"

    # Historical context in dataset for matching hour and weather
    hist_hour = accident_df[accident_df["hour"] == pred_hour]
    hist_weather = hist_hour[hist_hour["weather_condition"] == weather_cond]
    matching_count = int(len(hist_weather))
    matching_severe_rate = (
        float(hist_weather["severe_risk"].mean() * 100.0)
        if matching_count > 0
        else float(hist_hour["severe_risk"].mean() * 100.0)
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Estimated Severe-Risk Probability",
            f"{risk_prob:.1f}%",
            f"Predicted Class: {'Serious / Fatal Risk (1)' if pred_class == 1 else 'Slight Risk (0)'}",
            accent=tier_color,
        )
    with k2:
        render_kpi_card(
            "Risk Classification Tier",
            tier_label,
            f"Model: {selected_model}",
            accent=tier_color,
        )
    with k3:
        render_kpi_card(
            "Historical Count (Hour + Weather)",
            f"{matching_count:,} accidents",
            f"Observed Serious/Fatal Rate: {matching_severe_rate:.1f}%",
            accent="#38BDF8",
        )

    # Risk gauge chart
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_prob,
            number={"suffix": "%", "font": {"color": "#F8FAFC"}},
            title={"text": "Model-Estimated Serious/Fatal Risk Probability (Not a Guarantee)", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": tier_color},
                "bgcolor": "#111C33",
                "borderwidth": 1,
                "bordercolor": "#1E2D4A",
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [40, 60], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [60, 100], "color": "rgba(251, 113, 133, 0.18)"},
                ],
            },
        )
    )
    gauge.update_layout(
        paper_bgcolor="#0A1120",
        font=dict(color="#E6EDF7"),
        height=300,
        margin=dict(l=30, r=30, t=55, b=20),
    )
    st.plotly_chart(gauge, width="stretch")

    if submitted:
        auc_val = clf_models[selected_model]["metrics"]["ROC_AUC"]
        auc_txt = f"{auc_val:.4f}" if auc_val is not None else "N/A"
        st.info(f"Estimate computed from `{selected_model}` (Test ROC-AUC = {auc_txt}). Remember: this is a statistical model output, not a guaranteed forecast.")


def render_analytics_page(traffic_df: pd.DataFrame, accident_df: pd.DataFrame) -> None:
    st.subheader("Trend & Weather Analytics")
    tab1, tab2, tab3 = st.tabs(["Hourly Analysis", "Daily & Monthly Trends", "Weather Impact"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_hourly_traffic(traffic_df), width="stretch")
        with c2:
            st.plotly_chart(chart_hourly_accidents(accident_df), width="stretch")

    with tab2:
        st.plotly_chart(chart_daily_trends(traffic_df, accident_df), width="stretch")
        st.plotly_chart(chart_monthly_trends(traffic_df, accident_df), width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_weather_impact_traffic(traffic_df), width="stretch")
        with c2:
            st.plotly_chart(chart_weather_impact_accidents(accident_df), width="stretch")


def render_model_performance_page(summary: Dict[str, Any]) -> None:
    st.subheader("Model Performance, Feature Importance & Confusion Matrix")

    tab_reg, tab_clf = st.tabs(["Traffic Volume Regression", "Accident Risk Classification"])

    with tab_reg:
        reg_models = summary["regression"]["models"]
        st.caption(f"Evaluation Protocol: {summary['regression']['split']['split_strategy']} "
                   f"(Train: {summary['regression']['split']['train_rows']:,} rows, "
                   f"Test: {summary['regression']['split']['test_rows']:,} rows)")

        reg_rows = []
        for name, info in reg_models.items():
            m = info["metrics"]
            reg_rows.append(
                {
                    "Model": name,
                    "MAE": m["MAE"],
                    "MSE": m["MSE"],
                    "RMSE": m["RMSE"],
                    "R²": m["R2"],
                }
            )
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

        chosen_reg = st.selectbox("Inspect Regression Model Diagnostics", list(reg_models.keys()), index=2 if len(reg_models) > 2 else 0)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                chart_feature_importance(
                    reg_models[chosen_reg]["feature_importance"],
                    f"Top Features — {chosen_reg}",
                ),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                chart_actual_vs_predicted(
                    reg_models[chosen_reg]["sample_actual"],
                    reg_models[chosen_reg]["sample_predicted"],
                    chosen_reg,
                ),
                width="stretch",
            )

    with tab_clf:
        clf_models = summary["classification"]["models"]
        st.caption(f"Evaluation Protocol: {summary['classification']['split']['split_strategy']} "
                   f"(Train: {summary['classification']['split']['train_rows']:,} rows, "
                   f"Test: {summary['classification']['split']['test_rows']:,} rows, "
                   f"Positive Rate: {summary['classification']['split']['positive_rate_pct']}%)")

        clf_rows = []
        for name, info in clf_models.items():
            m = info["metrics"]
            clf_rows.append(
                {
                    "Model": name,
                    "Accuracy": m["Accuracy"],
                    "Precision": m["Precision"],
                    "Recall": m["Recall"],
                    "F1-score": m["F1"],
                    "ROC-AUC": m["ROC_AUC"],
                }
            )
        st.dataframe(pd.DataFrame(clf_rows), width="stretch", hide_index=True)

        chosen_clf = st.selectbox("Inspect Classification Model Diagnostics", list(clf_models.keys()), index=2 if len(clf_models) > 2 else 0)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                chart_confusion_matrix(clf_models[chosen_clf]["confusion_matrix"], chosen_clf),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                chart_feature_importance(
                    clf_models[chosen_clf]["feature_importance"],
                    f"Top Features — {chosen_clf}",
                ),
                width="stretch",
            )


def render_explorer_page(
    traffic_df: pd.DataFrame,
    accident_df: pd.DataFrame,
    summary: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    st.subheader("Dataset Exploration & Preprocessing Audit")

    with st.expander("Data Cleaning & Engineering Summary", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(render_source_badge(metadata.get("traffic", {}), "Traffic"), unsafe_allow_html=True)
            st.json(summary["preprocessing_reports"]["traffic"])
        with c2:
            st.markdown(render_source_badge(metadata.get("accidents", {}), "Accidents"), unsafe_allow_html=True)
            st.json(summary["preprocessing_reports"]["accidents"])

    dataset_choice = st.radio("Select Dataset to Explore", ["Traffic Volume Dataset", "Accident Records Dataset"], horizontal=True)

    if dataset_choice == "Traffic Volume Dataset":
        weathers = ["All"] + sorted(traffic_df["weather_main"].dropna().unique().tolist())
        sel_w = st.selectbox("Filter by Weather", weathers)
        hour_range = st.slider("Filter by Hour Range", 0, 23, (0, 23))
        view = traffic_df[(traffic_df["hour"] >= hour_range[0]) & (traffic_df["hour"] <= hour_range[1])]
        if sel_w != "All":
            view = view[view["weather_main"] == sel_w]
        st.write(f"Showing **{len(view):,}** matching rows (previewing first 500).")
        st.dataframe(view.head(500), width="stretch")
        st.download_button(
            "Download Filtered Traffic CSV",
            data=view.head(5000).to_csv(index=False).encode("utf-8"),
            file_name="filtered_traffic_volume.csv",
            mime="text/csv",
        )
    else:
        weathers = ["All"] + sorted(accident_df["weather_condition"].value_counts().head(10).index.tolist())
        sel_w = st.selectbox("Filter by Weather Condition", weathers)
        only_severe = st.checkbox("Show Serious / Fatal Accidents Only", value=False)
        view = accident_df.copy()
        if sel_w != "All":
            view = view[view["weather_condition"] == sel_w]
        if only_severe:
            view = view[view["severe_risk"] == 1]
        st.write(f"Showing **{len(view):,}** matching rows (previewing first 500).")
        st.dataframe(view.head(500), width="stretch")
        st.download_button(
            "Download Filtered Accident CSV",
            data=view.head(5000).to_csv(index=False).encode("utf-8"),
            file_name="filtered_accident_records.csv",
            mime="text/csv",
        )


def main() -> None:
    st.sidebar.markdown("## 🚦 Navigation")
    page = st.sidebar.radio(
        "Select View",
        [
            "Overview & KPIs",
            "Traffic Volume Prediction",
            "Accident Risk Prediction",
            "Trend & Weather Analytics",
            "Model Performance",
            "Dataset Exploration",
        ],
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("Retrain All Models", help="Re-run preprocessing and train all 6 ML models"):
        from train_models import run_training_pipeline

        try:
            with st.spinner("Training all regression and classification models..."):
                run_training_pipeline(force_download=False)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Retraining failed: {exc}")

    summary = load_training_summary()
    if summary is None:
        st.warning("Trained model artifacts were not found. Click below to initialize datasets and train all 6 models.")
        if st.button("Initialize Data & Train Models Now", type="primary"):
            from train_models import run_training_pipeline

            with st.spinner("Downloading/preparing datasets and training 6 ML models..."):
                run_training_pipeline(force_download=False)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        return

    try:
        traffic_df, accident_df, metadata = get_cleaned_data()
    except Exception as exc:
        st.error(f"Failed to load datasets: {exc}")
        return

    st.sidebar.markdown("### Model Artifacts")
    st.sidebar.caption(f"Best Volume Model: **{summary['regression']['split']['best_model']}**")
    st.sidebar.caption(f"Best Accident Model: **{summary['classification']['split']['best_model']}**")
    st.sidebar.caption(f"Trained: {summary['trained_at_utc'][:19]} UTC")

    if page == "Overview & KPIs":
        render_overview_page(traffic_df, accident_df, summary, metadata)
    elif page == "Traffic Volume Prediction":
        render_traffic_prediction_page(traffic_df, summary)
    elif page == "Accident Risk Prediction":
        render_accident_prediction_page(accident_df, summary)
    elif page == "Trend & Weather Analytics":
        render_analytics_page(traffic_df, accident_df)
    elif page == "Model Performance":
        render_model_performance_page(summary)
    elif page == "Dataset Exploration":
        render_explorer_page(traffic_df, accident_df, summary, metadata)


if __name__ == "__main__":
    main()
