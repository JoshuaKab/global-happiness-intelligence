import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
import joblib


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Global Happiness Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# =====================================================
# 3. LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    historical = pd.read_csv(
        DATA_DIR / "happiness_historical.csv"
    )

    analysis = pd.read_csv(
        DATA_DIR / "happiness_analysis.csv"
    )

    clusters = pd.read_csv(
        DATA_DIR / "happiness_clusters.csv"
    )

    predictions = pd.read_csv(
        DATA_DIR / "happiness_predictions.csv"
    )

    return historical, analysis, clusters, predictions


@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_DIR / "linear_happiness_model.pkl"
    )

    return model


df_historical, df_analysis, df_clusters, df_predictions = load_data()

model = load_model()


# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.title("🌍 Happiness Intelligence")

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    ### Global Happiness Platform

    Explore happiness trends, statistical relationships,
    country clusters and machine learning predictions.
    """
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "World Happiness Report | 2011–2025"
)

st.sidebar.caption(
    "Developed with Python, Machine Learning and Streamlit"
)


# =====================================================
# 5. MAIN HEADER
# =====================================================

st.title("🌍 Global Happiness Intelligence Platform")

st.markdown(
    """
    Explore global happiness trends, compare countries,
    investigate explanatory factors and discover insights
    through statistical analysis and machine learning.
    """
)

st.markdown("---")


# =====================================================
# 6. DATA PREPARATION
# =====================================================

latest_year = int(df_historical["year"].max())

latest_data = df_historical[
    df_historical["year"] == latest_year
].copy()

latest_data = latest_data.sort_values(
    "life_evaluation_3year_average",
    ascending=False
)

previous_year = latest_year - 1

previous_data = df_historical[
    df_historical["year"] == previous_year
]

global_average = latest_data[
    "life_evaluation_3year_average"
].mean()

previous_average = previous_data[
    "life_evaluation_3year_average"
].mean()

average_change = global_average - previous_average

highest_country = latest_data.iloc[0]

lowest_country = latest_data.iloc[-1]

total_countries = latest_data["country_name"].nunique()

total_observations = len(df_historical)


# =====================================================
# 7. EXECUTIVE KPI CARDS
# =====================================================

st.subheader("Executive Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Global Happiness Average",
        f"{global_average:.3f}",
        f"{average_change:+.3f} vs {previous_year}"
    )

with col2:

    st.metric(
        "Countries Analysed",
        f"{total_countries:,}"
    )

with col3:

    st.metric(
        "Highest Happiness Score",
        f"{highest_country['life_evaluation_3year_average']:.3f}",
        highest_country["country_name"]
    )

with col4:

    st.metric(
        "Lowest Happiness Score",
        f"{lowest_country['life_evaluation_3year_average']:.3f}",
        lowest_country["country_name"]
    )

st.markdown("---")


# =====================================================
# 8. GLOBAL HAPPINESS TREND
# =====================================================

st.subheader("Global Happiness Trends")

yearly_trends = (
    df_historical
    .groupby("year")
    .agg(
        Average_Happiness=(
            "life_evaluation_3year_average",
            "mean"
        ),
        Median_Happiness=(
            "life_evaluation_3year_average",
            "median"
        )
    )
    .reset_index()
)

fig_trend = go.Figure()

fig_trend.add_trace(
    go.Scatter(
        x=yearly_trends["year"],
        y=yearly_trends["Average_Happiness"],
        mode="lines+markers",
        name="Average Happiness",
        line=dict(width=3)
    )
)

fig_trend.add_trace(
    go.Scatter(
        x=yearly_trends["year"],
        y=yearly_trends["Median_Happiness"],
        mode="lines+markers",
        name="Median Happiness",
        line=dict(width=2, dash="dash")
    )
)

fig_trend.update_layout(
    title="Global Happiness: Historical Development",
    xaxis_title="Year",
    yaxis_title="Life Evaluation Score",
    template="plotly_white",
    hovermode="x unified",
    height=430
)

st.plotly_chart(
    fig_trend,
    width="stretch"
)


# =====================================================
# 9. HAPPINESS WORLD MAP
# =====================================================

st.markdown("---")

st.subheader(f"Global Happiness Distribution — {latest_year}")

fig_map = px.choropleth(
    latest_data,
    locations="country_name",
    locationmode="country names",
    color="life_evaluation_3year_average",
    hover_name="country_name",
    color_continuous_scale="RdYlGn",
    range_color=(0, 8),
    labels={
        "life_evaluation_3year_average": "Happiness Score"
    },
    title=f"Country Happiness Scores ({latest_year})"
)

fig_map.update_layout(
    template="plotly_white",
    height=550,
    geo=dict(
        showframe=False,
        showcoastlines=True,
        projection_type="natural earth"
    )
)

st.plotly_chart(
    fig_map,
    width="stretch"
)


# =====================================================
# 10. TOP AND BOTTOM COUNTRIES
# =====================================================

st.markdown("---")

st.subheader(f"Country Rankings — {latest_year}")

left_col, right_col = st.columns(2)

top_10 = latest_data.head(10).sort_values(
    "life_evaluation_3year_average"
)

bottom_10 = latest_data.tail(10).sort_values(
    "life_evaluation_3year_average",
    ascending=False
)

with left_col:

    st.markdown("### 🏆 Top 10 Happiest Countries")

    fig_top = px.bar(
        top_10,
        x="life_evaluation_3year_average",
        y="country_name",
        orientation="h",
        text="life_evaluation_3year_average",
        color="life_evaluation_3year_average",
        color_continuous_scale="Greens"
    )

    fig_top.update_layout(
        template="plotly_white",
        height=450,
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Happiness Score",
        yaxis_title=""
    )

    st.plotly_chart(
        fig_top,
        width="stretch"
    )


with right_col:

    st.markdown("### 📉 Bottom 10 Countries")

    fig_bottom = px.bar(
        bottom_10,
        x="life_evaluation_3year_average",
        y="country_name",
        orientation="h",
        text="life_evaluation_3year_average",
        color="life_evaluation_3year_average",
        color_continuous_scale="Reds"
    )

    fig_bottom.update_layout(
        template="plotly_white",
        height=450,
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Happiness Score",
        yaxis_title=""
    )

    st.plotly_chart(
        fig_bottom,
        width="stretch"
    )


# =====================================================
# 11. DATASET INFORMATION
# =====================================================

st.markdown("---")

with st.expander("📚 Dataset Information and Methodology"):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical Observations",
        f"{total_observations:,}"
    )

    col2.metric(
        "Unique Countries",
        f"{df_historical['country_name'].nunique():,}"
    )

    col3.metric(
        "Years Covered",
        f"{df_historical['year'].nunique():,}"
    )

    st.markdown(
        """
        **Data source:** World Happiness Report dataset.

        **Historical period:** 2011–2025, with 2013 absent
        from the supplied dataset.

        **Happiness measure:** Life evaluation using a
        three-year average.

        **Important:** The explanatory indicators are
        score-decomposition contributions. They should not
        be interpreted as direct measurements of the
        underlying social or economic conditions.
        """
    )

    st.dataframe(
        df_historical.head(10),
        width="stretch"
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Data Science & Machine Learning Portfolio Project"
)