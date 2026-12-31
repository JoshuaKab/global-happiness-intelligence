import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Predictive Intelligence",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# =====================================================
# 3. LOAD DATA
# =====================================================

@st.cache_data
def load_predictions():

    return pd.read_csv(
        DATA_DIR / "happiness_predictions.csv"
    )


@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_DIR / "linear_happiness_model.pkl"
    )


df_predictions = load_predictions()

model = load_model()


# =====================================================
# 4. VALIDATE DATA
# =====================================================

required_columns = [
    "country_name",
    "year",
    "Actual_Happiness",
    "Predicted_Happiness",
    "Prediction_Error",
    "Absolute_Error"
]

missing_columns = [
    column for column in required_columns
    if column not in df_predictions.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


df_predictions["year"] = (
    df_predictions["year"].astype(int)
)


# =====================================================
# 5. HEADER
# =====================================================

st.title("🤖 Predictive Intelligence Dashboard")

st.markdown(
    """
    Explore machine learning predictions of national
    happiness scores.

    Evaluate model performance, investigate prediction
    errors and compare actual happiness scores against
    model estimates.
    """
)

st.markdown("---")


# =====================================================
# 6. MODEL PERFORMANCE COMPARISON
# =====================================================

st.subheader("Machine Learning Model Performance")

model_comparison = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Persistence Baseline",
        "Random Forest",
        "XGBoost"
    ],

    "MAE": [
        0.1043,
        0.1119,
        0.1174,
        0.1320
    ],

    "RMSE": [
        0.1406,
        0.1545,
        0.1665,
        0.1854
    ],

    "R2": [
        0.9852,
        0.9822,
        0.9793,
        0.9743
    ]
})


st.dataframe(
    model_comparison.style.format({
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2": "{:.4f}"
    }),
    width="stretch",
    hide_index=True
)


# =====================================================
# 7. MODEL PERFORMANCE CHART
# =====================================================

col1, col2 = st.columns(2)

with col1:

    fig_mae = px.bar(
        model_comparison.sort_values("MAE"),
        x="Model",
        y="MAE",
        color="MAE",
        color_continuous_scale="RdYlGn_r",
        title="Mean Absolute Error"
    )

    fig_mae.update_layout(
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(
        fig_mae,
        width="stretch"
    )


with col2:

    fig_r2 = px.bar(
        model_comparison.sort_values("R2", ascending=False),
        x="Model",
        y="R2",
        color="R2",
        color_continuous_scale="Greens",
        title="Model R² Performance"
    )

    fig_r2.update_layout(
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(
        fig_r2,
        width="stretch"
    )


# =====================================================
# 8. CHAMPION MODEL KPIs
# =====================================================

st.markdown("---")

st.subheader("Champion Model — Linear Regression")

mae = mean_absolute_error(
    df_predictions["Actual_Happiness"],
    df_predictions["Predicted_Happiness"]
)

rmse = np.sqrt(
    mean_squared_error(
        df_predictions["Actual_Happiness"],
        df_predictions["Predicted_Happiness"]
    )
)

r2 = r2_score(
    df_predictions["Actual_Happiness"],
    df_predictions["Predicted_Happiness"]
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Mean Absolute Error",
    f"{mae:.4f}"
)

col2.metric(
    "Root Mean Squared Error",
    f"{rmse:.4f}"
)

col3.metric(
    "R² Score",
    f"{r2:.4f}"
)

col4.metric(
    "Test Observations",
    f"{len(df_predictions):,}"
)


# =====================================================
# 9. ACTUAL VS PREDICTED
# =====================================================

st.markdown("---")

st.subheader("Actual vs Predicted Happiness")

fig_actual = px.scatter(
    df_predictions,
    x="Actual_Happiness",
    y="Predicted_Happiness",
    color="year",
    hover_name="country_name",
    labels={
        "Actual_Happiness": "Actual Happiness",
        "Predicted_Happiness": "Predicted Happiness",
        "year": "Year"
    },
    title="Actual Happiness vs Model Predictions"
)

minimum = min(
    df_predictions["Actual_Happiness"].min(),
    df_predictions["Predicted_Happiness"].min()
)

maximum = max(
    df_predictions["Actual_Happiness"].max(),
    df_predictions["Predicted_Happiness"].max()
)

fig_actual.add_trace(
    go.Scatter(
        x=[minimum, maximum],
        y=[minimum, maximum],
        mode="lines",
        name="Perfect Prediction",
        line=dict(
            dash="dash",
            width=2
        )
    )
)

fig_actual.update_layout(
    template="plotly_white",
    height=600
)

st.plotly_chart(
    fig_actual,
    width="stretch"
)


# =====================================================
# 10. PREDICTION ERROR ANALYSIS
# =====================================================

st.markdown("---")

st.subheader("Prediction Error Distribution")

fig_error = px.histogram(
    df_predictions,
    x="Prediction_Error",
    color="year",
    barmode="overlay",
    opacity=0.7,
    nbins=35,
    title="Distribution of Prediction Errors"
)

fig_error.add_vline(
    x=0,
    line_dash="dash",
    line_width=2
)

fig_error.update_layout(
    template="plotly_white",
    height=450
)

st.plotly_chart(
    fig_error,
    width="stretch"
)

st.info(
    "Prediction Error = Actual Happiness − Predicted Happiness. "
    "Positive values indicate underprediction; negative values "
    "indicate overprediction."
)


# =====================================================
# 11. ANNUAL MODEL PERFORMANCE
# =====================================================

st.markdown("---")

st.subheader("Annual Prediction Performance")

annual_metrics = []

for year, group in df_predictions.groupby("year"):

    annual_metrics.append({

        "Year": year,

        "Observations": len(group),

        "MAE": mean_absolute_error(
            group["Actual_Happiness"],
            group["Predicted_Happiness"]
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                group["Actual_Happiness"],
                group["Predicted_Happiness"]
            )
        ),

        "R2": r2_score(
            group["Actual_Happiness"],
            group["Predicted_Happiness"]
        ),

        "Average Error": group["Prediction_Error"].mean()

    })


annual_df = pd.DataFrame(annual_metrics)

st.dataframe(
    annual_df.style.format({
        "MAE": "{:.4f}",
        "RMSE": "{:.4f}",
        "R2": "{:.4f}",
        "Average Error": "{:+.4f}"
    }),
    width="stretch",
    hide_index=True
)


fig_annual = px.line(
    annual_df,
    x="Year",
    y=["MAE", "RMSE"],
    markers=True,
    title="Annual Prediction Error Trends"
)

fig_annual.update_layout(
    template="plotly_white",
    height=450
)

st.plotly_chart(
    fig_annual,
    width="stretch"
)


# =====================================================
# 12. COUNTRY-LEVEL ERROR ANALYSIS
# =====================================================

st.markdown("---")

st.subheader("Country-Level Prediction Errors")

country_errors = (
    df_predictions
    .groupby("country_name")
    .agg(
        Observations=("Absolute_Error", "count"),
        MAE=("Absolute_Error", "mean"),
        Average_Error=("Prediction_Error", "mean")
    )
    .reset_index()
)

country_errors = country_errors.sort_values(
    "MAE",
    ascending=False
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Highest Prediction Errors")

    fig_high = px.bar(
        country_errors.head(10),
        x="MAE",
        y="country_name",
        orientation="h",
        color="MAE",
        color_continuous_scale="Reds",
        title="Countries with Highest MAE"
    )

    fig_high.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(
        fig_high,
        width="stretch"
    )


with col2:

    st.markdown("### Lowest Prediction Errors")

    lowest_errors = country_errors.sort_values(
        "MAE"
    ).head(10)

    fig_low = px.bar(
        lowest_errors,
        x="MAE",
        y="country_name",
        orientation="h",
        color="MAE",
        color_continuous_scale="Greens",
        title="Countries with Lowest MAE"
    )

    fig_low.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(
        fig_low,
        width="stretch"
    )


st.caption(
    "Country-level MAE is based on only two test observations "
    "per country. Treat these comparisons as exploratory."
)


# =====================================================
# 13. COUNTRY PREDICTION EXPLORER
# =====================================================

st.markdown("---")

st.subheader("Country Prediction Explorer")

available_countries = sorted(
    df_predictions["country_name"].unique()
)

selected_country = st.selectbox(
    "Select a country",
    available_countries,
    index=(
        available_countries.index("South Africa")
        if "South Africa" in available_countries
        else 0
    )
)

country_data = df_predictions[
    df_predictions["country_name"] == selected_country
].sort_values("year")


fig_country = go.Figure()

fig_country.add_trace(
    go.Scatter(
        x=country_data["year"],
        y=country_data["Actual_Happiness"],
        mode="lines+markers",
        name="Actual Happiness"
    )
)

fig_country.add_trace(
    go.Scatter(
        x=country_data["year"],
        y=country_data["Predicted_Happiness"],
        mode="lines+markers",
        name="Predicted Happiness",
        line=dict(dash="dash")
    )
)

fig_country.update_layout(
    title=f"Actual vs Predicted: {selected_country}",
    xaxis_title="Year",
    yaxis_title="Happiness Score",
    template="plotly_white",
    height=450
)

st.plotly_chart(
    fig_country,
    width="stretch"
)


st.dataframe(
    country_data[
        [
            "year",
            "Actual_Happiness",
            "Predicted_Happiness",
            "Prediction_Error",
            "Absolute_Error"
        ]
    ].round(4),
    width="stretch",
    hide_index=True
)


# =====================================================
# 14. EXPORT RESULTS
# =====================================================

st.markdown("---")

st.subheader("Download Prediction Results")

st.download_button(
    "⬇️ Download Predictions",
    data=df_predictions.to_csv(index=False),
    file_name="happiness_predictions.csv",
    mime="text/csv"
)

st.download_button(
    "⬇️ Download Model Comparison",
    data=model_comparison.to_csv(index=False),
    file_name="happiness_model_comparison.csv",
    mime="text/csv"
)


# =====================================================
# 15. METHODOLOGY
# =====================================================

with st.expander("Machine Learning Methodology"):

    st.markdown(
        """
        **Champion model:** Linear Regression.

        **Training observations:** 563.

        **Testing observations:** 284.

        **Training period:** 2020–2023.

        **Testing period:** 2024–2025.

        **Prediction target:** Current-year life evaluation.

        **Predictors:** Previous-year life evaluation and
        six previous-year explanatory score contributions.

        **Persistence baseline:** Uses previous-year happiness
        as the prediction for the current year.

        **Important limitations:**

        - The target is a three-year average.
        - Adjacent target windows overlap.
        - The model predicts later observations for countries
          with historical records.
        - Performance does not establish generalisation to
          entirely unseen countries.
        - Historical associations do not establish causation.
        - Further rolling-origin validation is recommended.
        """
    )


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Machine Learning & Predictive Analytics"
)