"""Interactive Plotly visualization builders for the dark-navy dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PLOT_BG = "#111C33"
PAPER_BG = "#0A1120"
GRID_COLOR = "#1E2D4A"
TEXT_COLOR = "#E6EDF7"
CYAN = "#00D4FF"
SKY = "#38BDF8"
BLUE = "#2563EB"
AMBER = "#F59E0B"
CORAL = "#FB7185"
EMERALD = "#10B981"

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR)),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=TEXT_COLOR, size=12),
        height=height,
        margin=dict(l=45, r=25, t=50, b=45),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(bgcolor="rgba(17,28,51,0.7)", bordercolor=GRID_COLOR, borderwidth=1),
    )
    return fig


def chart_hourly_traffic(traffic_df: pd.DataFrame) -> go.Figure:
    hourly = (
        traffic_df.groupby(["hour", "is_weekend"], as_index=False)["traffic_volume"]
        .mean()
        .assign(day_type=lambda d: np.where(d["is_weekend"] == 1, "Weekend", "Weekday"))
    )
    fig = px.line(
        hourly,
        x="hour",
        y="traffic_volume",
        color="day_type",
        markers=True,
        color_discrete_map={"Weekday": CYAN, "Weekend": AMBER},
        labels={"hour": "Hour of Day (0–23)", "traffic_volume": "Avg Traffic Volume (vehicles/hr)", "day_type": "Day Type"},
    )
    fig.update_xaxes(dtick=2)
    return _apply_dark_layout(fig, "Hourly Traffic Volume Profile: Weekday vs Weekend")


def chart_hourly_accidents(accident_df: pd.DataFrame) -> go.Figure:
    hourly = (
        accident_df.groupby("hour", as_index=False)
        .agg(
            accident_count=("severe_risk", "size"),
            severe_rate=("severe_risk", "mean"),
        )
    )
    hourly["severe_rate_pct"] = hourly["severe_rate"] * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hourly["hour"],
            y=hourly["accident_count"],
            name="Accident Count",
            marker_color=SKY,
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["severe_rate_pct"],
            name="Serious / Fatal Rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=CORAL, width=2.5),
        )
    )
    fig = _apply_dark_layout(fig, "Hourly Accident Counts & Serious/Fatal Rate")
    fig.update_layout(
        xaxis=dict(title="Hour of Day (0–23)", dtick=2, gridcolor=GRID_COLOR),
        yaxis=dict(title="Recorded Accidents", gridcolor=GRID_COLOR),
        yaxis2=dict(
            title="Serious / Fatal Rate (%)",
            overlaying="y",
            side="right",
            showgrid=False,
            color=CORAL,
        ),
    )
    return fig


def chart_daily_trends(traffic_df: pd.DataFrame, accident_df: pd.DataFrame) -> go.Figure:
    t_day = (
        traffic_df.groupby("weekday_name", as_index=False)["traffic_volume"]
        .mean()
        .set_index("weekday_name")
        .reindex(WEEKDAY_ORDER)
        .reset_index()
    )
    a_day = (
        accident_df.groupby("weekday_name", as_index=False)
        .size()
        .rename(columns={"size": "accident_count"})
        .set_index("weekday_name")
        .reindex(WEEKDAY_ORDER)
        .reset_index()
    )
    merged = t_day.merge(a_day, on="weekday_name", how="outer")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=merged["weekday_name"],
            y=merged["traffic_volume"],
            name="Avg Traffic Volume (veh/hr)",
            marker_color=CYAN,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=merged["weekday_name"],
            y=merged["accident_count"],
            name="Total Accidents",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=AMBER, width=3),
        )
    )
    fig = _apply_dark_layout(fig, "Day-of-Week Trends: Traffic Volume vs Accident Counts")
    fig.update_layout(
        yaxis=dict(title="Avg Traffic Volume", gridcolor=GRID_COLOR),
        yaxis2=dict(title="Accident Count", overlaying="y", side="right", showgrid=False, color=AMBER),
    )
    return fig


def chart_monthly_trends(traffic_df: pd.DataFrame, accident_df: pd.DataFrame) -> go.Figure:
    t_m = traffic_df.groupby("month", as_index=False)["traffic_volume"].mean()
    a_m = accident_df.groupby("month", as_index=False).size().rename(columns={"size": "accident_count"})
    merged = pd.DataFrame({"month": range(1, 13)}).merge(t_m, on="month", how="left").merge(a_m, on="month", how="left")
    merged["month_label"] = merged["month"].map(lambda m: MONTH_NAMES[m - 1])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=merged["month_label"],
            y=merged["traffic_volume"],
            name="Avg Traffic Volume",
            mode="lines+markers",
            line=dict(color=CYAN, width=3),
        )
    )
    fig.add_trace(
        go.Bar(
            x=merged["month_label"],
            y=merged["accident_count"],
            name="Accident Count",
            yaxis="y2",
            marker_color=BLUE,
            opacity=0.65,
        )
    )
    fig = _apply_dark_layout(fig, "Monthly Trends: Traffic Volume & Accident Counts")
    fig.update_layout(
        yaxis=dict(title="Avg Traffic Volume", gridcolor=GRID_COLOR),
        yaxis2=dict(title="Accident Count", overlaying="y", side="right", showgrid=False, color=SKY),
    )
    return fig


def chart_weather_impact_traffic(traffic_df: pd.DataFrame) -> go.Figure:
    weather_stats = (
        traffic_df.groupby("weather_main", as_index=False)
        .agg(avg_volume=("traffic_volume", "mean"), count=("traffic_volume", "size"))
        .sort_values("avg_volume", ascending=True)
    )
    fig = px.bar(
        weather_stats,
        x="avg_volume",
        y="weather_main",
        orientation="h",
        color="avg_volume",
        color_continuous_scale=["#1D4ED8", "#00D4FF"],
        hover_data=["count"],
        labels={"avg_volume": "Average Traffic Volume (veh/hr)", "weather_main": "Weather Condition"},
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_dark_layout(fig, "Weather Impact on Average Traffic Volume")


def chart_weather_impact_accidents(accident_df: pd.DataFrame) -> go.Figure:
    top_weather = accident_df["weather_condition"].value_counts().head(8).index
    sub = accident_df[accident_df["weather_condition"].isin(top_weather)]
    stats = (
        sub.groupby("weather_condition", as_index=False)
        .agg(
            accidents=("severe_risk", "size"),
            severe_rate=("severe_risk", lambda s: s.mean() * 100.0),
        )
        .sort_values("severe_rate", ascending=True)
    )
    fig = px.bar(
        stats,
        x="severe_rate",
        y="weather_condition",
        orientation="h",
        color="severe_rate",
        color_continuous_scale=["#0284C7", "#FB7185"],
        hover_data=["accidents"],
        labels={"severe_rate": "Serious / Fatal Crash Rate (%)", "weather_condition": "Weather Condition"},
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_dark_layout(fig, "Weather Impact on Serious / Fatal Crash Rate (%)")


def chart_feature_importance(items: List[Dict[str, Any]], title: str) -> go.Figure:
    if not items:
        return _apply_dark_layout(go.Figure(), title)
    df = pd.DataFrame(items).sort_values("importance", ascending=True)
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale=["#1E40AF", "#00D4FF"],
        labels={"importance": "Relative Importance", "feature": "Engineered Feature"},
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_dark_layout(fig, title, height=430)


def chart_confusion_matrix(cm: List[List[int]], model_name: str) -> go.Figure:
    z = np.array(cm)
    labels = ["Slight (0)", "Serious / Fatal (1)"]
    text = [[f"{val:,}" for val in row] for row in z]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Predicted: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#F8FAFC"},
            colorscale=[[0.0, "#0F1D36"], [0.5, "#0284C7"], [1.0, "#00D4FF"]],
            showscale=True,
        )
    )
    fig = _apply_dark_layout(fig, f"Confusion Matrix — {model_name}", height=360)
    fig.update_yaxes(autorange="reversed")
    return fig


def chart_actual_vs_predicted(actual: List[float], predicted: List[float], model_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="Test Samples",
            marker=dict(color=CYAN, size=6, opacity=0.65),
        )
    )
    max_val = max(max(actual, default=1), max(predicted, default=1))
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=AMBER, dash="dash", width=2),
        )
    )
    fig = _apply_dark_layout(fig, f"Actual vs Predicted Traffic Volume — {model_name}", height=370)
    fig.update_xaxes(title="Actual Traffic Volume (vehicles/hr)")
    fig.update_yaxes(title="Predicted Traffic Volume (vehicles/hr)")
    return fig
