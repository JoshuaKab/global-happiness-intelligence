import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Country Comparison",
    page_icon="⚖️",
    layout="wide"
)


# =====================================================
# 2. LOAD DATA
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


@st.cache_data
def load_data():

    historical = pd.read_csv(
        DATA_DIR / "happiness_historical.csv"
    )

    analysis = pd.read_csv(
        DATA_DIR / "happiness_analysis.csv"
    )

    return historical, analysis


df_historical, df_analysis = load_data()


# =====================================================
# 3. HEADER
# =====================================================

st.title("⚖️ Country Comparison Dashboard")

st.markdown(
    """
    Compare countries across happiness scores and their
    explanatory indicators.

    Explore historical differences and investigate how
    the underlying score contributions vary between countries.
    """
)

st.markdown("---")


# =====================================================
# 4. COUNTRY SELECTION
# =====================================================

available_countries = sorted(
    df_historical["country_name"].unique()
)

default_countries = [
    country for country in [
        "South Africa",
        "Finland",
        "United States"
    ]
    if country in available_countries
]

selected_countries = st.multiselect(
    "Select countries to compare",
    options=available_countries,
    default=default_countries
)

if len(selected_countries) < 2:

    st.warning("Please select at least two countries.")

    st.stop()


# =====================================================
# 5. YEAR SELECTION
# =====================================================

available_years = sorted(
    df_historical["year"].unique()
)

selected_year = st.selectbox(
    "Select comparison year",
    available_years,
    index=len(available_years) - 1
)


# =====================================================
# 6. FILTER DATA
# =====================================================

comparison_data = df_historical[
    (df_historical["country_name"].isin(selected_countries))
    &
    (df_historical["year"] == selected_year)
].copy()

if comparison_data.empty:

    st.warning(
        "No data available for the selected countries and year."
    )

    st.stop()


# =====================================================
# 7. HAPPINESS SCORE COMPARISON
# =====================================================

st.markdown("---")

st.subheader(
    f"Happiness Score Comparison — {selected_year}"
)

fig_happiness = px.bar(
    comparison_data.sort_values(
        "life_evaluation_3year_average",
        ascending=False
    ),
    x="country_name",
    y="life_evaluation_3year_average",
    color="life_evaluation_3year_average",
    color_continuous_scale="RdYlGn",
    text="life_evaluation_3year_average",
    labels={
        "country_name": "Country",
        "life_evaluation_3year_average": "Happiness Score"
    }
)

fig_happiness.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

fig_happiness.update_layout(
    template="plotly_white",
    height=450,
    showlegend=False,
    coloraxis_showscale=False
)

st.plotly_chart(
    fig_happiness,
    width="stretch"
)


# =====================================================
# 8. COMPARISON TABLE
# =====================================================

st.subheader("Country Comparison Statistics")

comparison_table = comparison_data[
    [
        "country_name",
        "year",
        "rank",
        "life_evaluation_3year_average"
    ]
].copy()

comparison_table = comparison_table.rename(
    columns={
        "country_name": "Country",
        "year": "Year",
        "rank": "World Rank",
        "life_evaluation_3year_average": "Happiness Score"
    }
)

comparison_table["Happiness Score"] = (
    comparison_table["Happiness Score"].round(3)
)

st.dataframe(
    comparison_table,
    width="stretch",
    hide_index=True
)


# =====================================================
# 9. EXPLANATORY INDICATOR COMPARISON
# =====================================================

st.markdown("---")

st.subheader("Happiness Indicator Comparison")

indicator_labels = {
    "explained_by_log_gdp_per_capita": "GDP Contribution",
    "explained_by_social_support": "Social Support",
    "explained_by_healthy_life_expectancy": "Healthy Life Expectancy",
    "explained_by_freedom_to_make_life_choices": "Freedom",
    "explained_by_generosity": "Generosity",
    "explained_by_perceptions_of_corruption": "Perceptions of Corruption"
}

driver_data = df_analysis[
    (df_analysis["country_name"].isin(selected_countries))
    &
    (df_analysis["year"] == selected_year)
].copy()

if not driver_data.empty:

    available_indicators = [
        column for column in indicator_labels
        if column in driver_data.columns
        and driver_data[column].notna().any()
    ]

    indicator_data = driver_data.melt(
        id_vars=["country_name"],
        value_vars=available_indicators,
        var_name="Indicator",
        value_name="Contribution"
    )

    indicator_data["Indicator"] = (
        indicator_data["Indicator"].map(indicator_labels)
    )

    fig_indicators = px.bar(
        indicator_data,
        x="Indicator",
        y="Contribution",
        color="country_name",
        barmode="group",
        title=f"Explanatory Contributions — {selected_year}",
        labels={
            "country_name": "Country",
            "Contribution": "Score Contribution"
        }
    )

    fig_indicators.update_layout(
        template="plotly_white",
        height=500,
        xaxis_tickangle=-30
    )

    st.plotly_chart(
        fig_indicators,
        width="stretch"
    )

    st.info(
        "These indicators are World Happiness Report score "
        "decomposition contributions, not independent measurements "
        "of GDP, health, freedom or other underlying conditions."
    )

else:

    st.info(
        "Explanatory indicator data is unavailable for this "
        "year or country selection. Historical happiness "
        "scores remain available."
    )


# =====================================================
# 10. HISTORICAL COUNTRY COMPARISON
# =====================================================

st.markdown("---")

st.subheader("Historical Happiness Comparison")

historical_comparison = df_historical[
    df_historical["country_name"].isin(selected_countries)
].copy()

fig_history = px.line(
    historical_comparison,
    x="year",
    y="life_evaluation_3year_average",
    color="country_name",
    markers=True,
    labels={
        "year": "Year",
        "life_evaluation_3year_average": "Happiness Score",
        "country_name": "Country"
    }
)

fig_history.update_layout(
    template="plotly_white",
    height=500,
    hovermode="x unified"
)

st.plotly_chart(
    fig_history,
    width="stretch"
)


# =====================================================
# 11. DOWNLOAD COMPARISON DATA
# =====================================================

st.markdown("---")

st.subheader("Export Comparison Results")

csv_data = historical_comparison.to_csv(
    index=False
)

st.download_button(
    "⬇️ Download Historical Comparison",
    data=csv_data,
    file_name="country_happiness_comparison.csv",
    mime="text/csv"
)


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Country comparison and historical analysis"
)