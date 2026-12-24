
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Climate Insights | Weather Analytics",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background: #F3F6FA;
    }

    [data-testid="stSidebar"] {
        background: #14283C;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    .main-title {
        font-size: 35px;
        font-weight: 800;
        color: #14283C;
        margin-bottom: 0;
    }

    .sub-title {
        color: #64748B;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 3px 12px rgba(20,40,60,0.04);
    }

    .metric-label {
        color: #64748B;
        font-size: 13px;
        font-weight: 600;
    }

    .metric-value {
        color: #14283C;
        font-size: 27px;
        font-weight: 800;
        margin-top: 5px;
    }

    .metric-note {
        color: #64748B;
        font-size: 12px;
    }

    .section-title {
        color: #14283C;
        font-size: 21px;
        font-weight: 750;
        margin-top: 15px;
    }

    .info-card {
        background: #E8F1FA;
        padding: 16px;
        border-radius: 12px;
        color: #14283C;
        border-left: 4px solid #3B82A0;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    .stButton button {
        border-radius: 9px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    history = pd.read_csv(ROOT / "history.csv", parse_dates=["date"])
    holdout = pd.read_csv(ROOT / "holdout.csv", parse_dates=["date"])
    metrics = pd.read_csv(ROOT / "metrics.csv")
    seasonality = pd.read_csv(ROOT / "seasonality.csv")

    history = history.sort_values("date")
    holdout = holdout.sort_values("date")

    return history, holdout, metrics, seasonality


try:
    history, holdout, metrics, seasonality = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.info("Make sure history.csv, holdout.csv, metrics.csv and seasonality.csv are in the same folder as app.py.")
    st.stop()


# --------------------------------------------------
# FORECAST CALCULATION
# Same feature engineering as analysis.py
# --------------------------------------------------

def calculate_forecast(data):
    series = (
        data.set_index("date")["value"]
        .sort_index()
        .asfreq("MS")
    )

    if series.isna().any():
        raise ValueError("Missing monthly observations found.")

    dates = series.index.append(
        pd.DatetimeIndex([
            series.index[-1] + pd.offsets.MonthBegin()
        ])
    )

    values = series.reindex(dates)

    features = pd.DataFrame(index=dates)
    features["previous_month"] = values.shift(1)
    features["previous_year"] = values.shift(12)
    features["season_sin"] = np.sin(2 * np.pi * dates.month / 12)
    features["season_cos"] = np.cos(2 * np.pi * dates.month / 12)

    usable = features.dropna().index.intersection(series.index)

    model = LinearRegression()
    model.fit(features.loc[usable], series.loc[usable])

    prediction = model.predict(features.iloc[[-1]])[0]

    return dates[-1], prediction


try:
    forecast_date, forecast_value = calculate_forecast(history)
except Exception as error:
    st.error(f"Unable to calculate forecast: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("# 🌦️")
    st.markdown("## CLIMATE INSIGHTS")
    st.caption("WEATHER ANALYTICS PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Overview",
            "📈 Temperature Trends",
            "🤖 Prediction & Model",
            "🌤️ Seasonal Insights",
            "📂 Data Explorer"
        ]
    )

    st.divider()

    st.markdown("### Dataset Information")
    st.write("📅 January 1920 – December 1939")
    st.write(f"📊 {len(history)} observations")
    st.write("🌡️ Temperature in °C")

    st.divider()
    st.caption("Historical weather analysis project")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">Weather Analytics Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Explore historical temperature patterns, '
    'machine learning predictions and seasonal behaviour.</p>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# REUSABLE METRIC CARD
# --------------------------------------------------

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "🏠 Overview":

    st.markdown("## Welcome to Climate Insights")
    st.write(
        "A historical weather analysis application using "
        "machine learning and statistical visualisation."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "OBSERVATIONS",
            f"{len(history)}",
            "Monthly records"
        )

    with c2:
        metric_card(
            "AVERAGE TEMPERATURE",
            f"{history['value'].mean():.2f}°C",
            "Across the full archive"
        )

    with c3:
        metric_card(
            "NEXT-MONTH ESTIMATE",
            f"{forecast_value:.2f}°C",
            forecast_date.strftime("%B %Y")
        )

    with c4:
        regression_mae = metrics.loc[
            metrics["method"] == "regression", "MAE"
        ].iloc[0]

        metric_card(
            "REGRESSION MAE",
            f"{regression_mae:.3f}°C",
            "Historical holdout error"
        )

    st.markdown('<p class="section-title">Historical Temperature Overview</p>',
                unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        history["date"],
        history["value"],
        linewidth=1.8,
        color="#2878A5"
    )

    ax.set_ylabel("Temperature (°C)")
    ax.set_xlabel("Year")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("""
    <div class="info-card">
        <b>Project objective:</b> Analyse historical monthly temperatures,
        identify seasonal patterns and compare a linear regression model
        against a previous-year baseline.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# TEMPERATURE TRENDS PAGE
# --------------------------------------------------

elif page == "📈 Temperature Trends":

    st.markdown("## Historical Temperature Trends")

    min_year = int(history["date"].dt.year.min())
    max_year = int(history["date"].dt.year.max())

    selected_years = st.slider(
        "Select year range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )

    filtered = history[
        history["date"].dt.year.between(
            selected_years[0], selected_years[1]
        )
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Average", f"{filtered['value'].mean():.2f}°C")
    col2.metric("Maximum", f"{filtered['value'].max():.2f}°C")
    col3.metric("Minimum", f"{filtered['value'].min():.2f}°C")

    st.markdown("### Monthly Temperature Timeline")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        filtered["date"],
        filtered["value"],
        color="#2878A5",
        linewidth=1.8,
        label="Observed temperature"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Temperature Distribution")

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.hist(
        filtered["value"],
        bins=18,
        color="#56A6B9",
        edgecolor="white"
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# PREDICTION AND MODEL PAGE
# --------------------------------------------------

elif page == "🤖 Prediction & Model":

    st.markdown("## Machine Learning Prediction")

    st.markdown(
        f"""
        <div class="info-card">
            <b>Historical next-month estimate</b><br>
            {forecast_date.strftime("%B %Y")}<br>
            <span style="font-size:30px;font-weight:800;">
                {forecast_value:.2f} °C
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    st.markdown("### Model Performance Comparison")

    regression = metrics[metrics["method"] == "regression"].iloc[0]
    baseline = metrics[metrics["method"] == "baseline"].iloc[0]

    c1, c2 = st.columns(2)

    with c1:
        metric_card(
            "REGRESSION MAE",
            f"{regression['MAE']:.3f}",
            "Mean Absolute Error (°C)"
        )

    with c2:
        metric_card(
            "BASELINE MAE",
            f"{baseline['MAE']:.3f}",
            "Mean Absolute Error (°C)"
        )

    c3, c4 = st.columns(2)

    with c3:
        metric_card(
            "REGRESSION RMSE",
            f"{regression['RMSE']:.3f}",
            "Root Mean Squared Error (°C)"
        )

    with c4:
        metric_card(
            "BASELINE RMSE",
            f"{baseline['RMSE']:.3f}",
            "Root Mean Squared Error (°C)"
        )

    st.markdown("### Actual vs Predicted Values")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        holdout["date"],
        holdout["actual"],
        label="Actual",
        linewidth=2,
        color="#14283C"
    )

    ax.plot(
        holdout["date"],
        holdout["regression"],
        label="Regression",
        linewidth=1.7,
        color="#E58B45"
    )

    ax.plot(
        holdout["date"],
        holdout["baseline"],
        label="Baseline",
        linewidth=1.5,
        color="#399B83"
    )

    ax.set_ylabel("Temperature (°C)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Error Comparison")

    comparison = metrics.set_index("method")[["MAE", "RMSE"]]
    st.bar_chart(comparison)

    st.info(
        "The regression model achieved lower MAE and RMSE than the "
        "baseline on this particular historical holdout period. "
        "This does not guarantee future accuracy."
    )

    st.warning(
        "The January 1940 estimate is a historical next-month estimate, "
        "not a live weather forecast."
    )


# --------------------------------------------------
# SEASONAL INSIGHTS PAGE
# --------------------------------------------------

elif page == "🌤️ Seasonal Insights":

    st.markdown("## Monthly Seasonal Analysis")

    seasonality = seasonality.copy()

    month_names = {
        1: "January", 2: "February", 3: "March",
        4: "April", 5: "May", 6: "June",
        7: "July", 8: "August", 9: "September",
        10: "October", 11: "November", 12: "December"
    }

    seasonality["month_name"] = seasonality["month"].map(month_names)
    seasonality = seasonality.sort_values("month")

    warmest = seasonality.loc[
        seasonality["mean_temperature_C"].idxmax()
    ]

    coldest = seasonality.loc[
        seasonality["mean_temperature_C"].idxmin()
    ]

    c1, c2 = st.columns(2)

    with c1:
        metric_card(
            "WARMEST MONTH",
            warmest["month_name"],
            f"{warmest['mean_temperature_C']:.2f}°C average"
        )

    with c2:
        metric_card(
            "COLDEST MONTH",
            coldest["month_name"],
            f"{coldest['mean_temperature_C']:.2f}°C average"
        )

    st.markdown("### Average Temperature by Month")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        seasonality["month_name"],
        seasonality["mean_temperature_C"],
        color="#3D91AD",
        edgecolor="white"
    )

    ax.set_ylabel("Mean Temperature (°C)")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Seasonal Data")
    st.dataframe(
        seasonality[["month_name", "mean_temperature_C"]].rename(
            columns={
                "month_name": "Month",
                "mean_temperature_C": "Average Temperature (°C)"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# DATA EXPLORER PAGE
# --------------------------------------------------

elif page == "📂 Data Explorer":

    st.markdown("## Historical Dataset Explorer")

    st.write("Explore the original monthly weather observations.")

    search_year = st.selectbox(
        "Filter by year",
        ["All years"] + sorted(
            history["date"].dt.year.unique().tolist()
        )
    )

    if search_year == "All years":
        displayed = history.copy()
    else:
        displayed = history[
            history["date"].dt.year == search_year
        ]

    st.metric("Records displayed", len(displayed))

    st.dataframe(
        displayed,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Historical Data",
        data=displayed.to_csv(index=False).encode("utf-8"),
        file_name="weather_historical_data.csv",
        mime="text/csv"
    )

    st.markdown("### Download Model Results")

    st.download_button(
        "⬇️ Download Holdout Predictions",
        data=holdout.to_csv(index=False).encode("utf-8"),
        file_name="weather_holdout_predictions.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Download Model Metrics",
        data=metrics.to_csv(index=False).encode("utf-8"),
        file_name="weather_model_metrics.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇️ Download Seasonal Analysis",
        data=seasonality.to_csv(index=False).encode("utf-8"),
        file_name="weather_seasonality.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CLIMATE INSIGHTS | Historical Weather Data Analysis & Prediction | "
    "Machine Learning Project"
)
