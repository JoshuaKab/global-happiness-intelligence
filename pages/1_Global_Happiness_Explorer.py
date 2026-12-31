import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Global Happiness Explorer",
    page_icon="🌍",
    layout="wide"
)


# =====================================================
# 2. LOAD DATA
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"


@st.cache_data
def load_data():

    df = pd.read_csv(
        DATA_DIR / "happiness_historical.csv"
    )

    return df


df = load_data()


# =====================================================
# 3. PAGE HEADER
# =====================================================

st.title("🌍 Global Happiness Explorer")

st.markdown(
    """
    Explore happiness scores across countries and years.

    Investigate geographical differences, compare country
    rankings and understand how happiness has evolved
    over time.
    """
)

st.markdown("---")


# =====================================================
# 4. SIDEBAR FILTERS
# =====================================================

st.sidebar.header("Explorer Filters")

available_years = sorted(
    df["year"].unique()
)

selected_year = st.sidebar.selectbox(
    "Select Year",
    available_years,
    index=len(available_years) - 1
)

year_data = df[
    df["year"] == selected_year
].copy()


available_countries = sorted(
    df["country_name"].unique()
)

selected_country = st.sidebar.selectbox(
    "Select Country",
    available_countries,
    index=available_countries.index("South Africa")
    if "South Africa" in available_countries else 0
)


# =====================================================
# 5. YEARLY KPI CARDS
# =====================================================

st.subheader(f"Global Happiness Overview — {selected_year}")

global_average = year_data[
    "life_evaluation_3year_average"
].mean()

highest_score = year_data[
    "life_evaluation_3year_average"
].max()

lowest_score = year_data[
    "life_evaluation_3year_average"
].min()

number_countries = year_data[
    "country_name"
].nunique()


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Global Average",
    f"{global_average:.3f}"
)

col2.metric(
    "Highest Score",
    f"{highest_score:.3f}"
)

col3.metric(
    "Lowest Score",
    f"{lowest_score:.3f}"
)

col4.metric(
    "Countries",
    f"{number_countries}"
)

st.markdown("---")


# =====================================================
# 6. INTERACTIVE WORLD MAP
# =====================================================

st.subheader("Global Happiness Map")

fig_map = px.choropleth(
    year_data,
    locations="country_name",
    locationmode="country names",
    color="life_evaluation_3year_average",
    hover_name="country_name",
    color_continuous_scale="RdYlGn",
    range_color=(0, 8),
    labels={
        "life_evaluation_3year_average": "Happiness Score"
    },
    title=f"World Happiness Distribution — {selected_year}"
)

fig_map.update_layout(
    template="plotly_white",
    height=600,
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
# 7. COUNTRY RANKINGS
# =====================================================

st.markdown("---")

st.subheader(f"Country Happiness Rankings — {selected_year}")

ranking_data = year_data.sort_values(
    "life_evaluation_3year_average",
    ascending=False
).reset_index(drop=True)

ranking_data.insert(
    0,
    "Position",
    range(1, len(ranking_data) + 1)
)

ranking_data = ranking_data.rename(
    columns={
        "country_name": "Country",
        "life_evaluation_3year_average": "Happiness Score"
    }
)

ranking_data["Happiness Score"] = ranking_data[
    "Happiness Score"
].round(3)

col1, col2 = st.columns([2, 1])

with col1:

    st.dataframe(
        ranking_data[
            ["Position", "Country", "Happiness Score"]
        ],
        width="stretch",
        height=450,
        hide_index=True
    )

with col2:

    st.markdown("### Explore Rankings")

    ranking_position = ranking_data[
        ranking_data["Country"] == selected_country
    ]

    if not ranking_position.empty:

        st.metric(
            "Selected Country Rank",
            int(ranking_position["Position"].iloc[0])
        )

        st.metric(
            "Happiness Score",
            f"{ranking_position['Happiness Score'].iloc[0]:.3f}"
        )

    st.download_button(
        "⬇️ Download Country Rankings",
        data=ranking_data.to_csv(index=False),
        file_name=f"happiness_rankings_{selected_year}.csv",
        mime="text/csv"
    )


# =====================================================
# 8. COUNTRY HISTORICAL TREND
# =====================================================

st.markdown("---")

st.subheader(f"Historical Happiness Trend — {selected_country}")

country_history = df[
    df["country_name"] == selected_country
].sort_values("year")


fig_country = go.Figure()

fig_country.add_trace(
    go.Scatter(
        x=country_history["year"],
        y=country_history["life_evaluation_3year_average"],
        mode="lines+markers",
        name=selected_country,
        line=dict(width=3),
        marker=dict(size=8)
    )
)

fig_country.update_layout(
    title=f"Happiness Development: {selected_country}",
    xaxis_title="Year",
    yaxis_title="Life Evaluation Score",
    template="plotly_white",
    height=450
)

st.plotly_chart(
    fig_country,
    width="stretch"
)


# =====================================================
# 9. COUNTRY VS GLOBAL AVERAGE
# =====================================================

st.markdown("---")

st.subheader("Country vs Global Happiness Average")

global_trend = (
    df.groupby("year")[
        "life_evaluation_3year_average"
    ]
    .mean()
    .reset_index()
)

global_trend.columns = [
    "year",
    "Global Average"
]

country_comparison = country_history[
    ["year", "life_evaluation_3year_average"]
].merge(
    global_trend,
    on="year",
    how="left"
)

country_comparison = country_comparison.rename(
    columns={
        "life_evaluation_3year_average": selected_country
    }
)

fig_comparison = go.Figure()

fig_comparison.add_trace(
    go.Scatter(
        x=country_comparison["year"],
        y=country_comparison[selected_country],
        mode="lines+markers",
        name=selected_country,
        line=dict(width=3)
    )
)

fig_comparison.add_trace(
    go.Scatter(
        x=country_comparison["year"],
        y=country_comparison["Global Average"],
        mode="lines+markers",
        name="Global Average",
        line=dict(width=2, dash="dash")
    )
)

fig_comparison.update_layout(
    title=f"{selected_country} vs Global Average",
    xaxis_title="Year",
    yaxis_title="Life Evaluation Score",
    template="plotly_white",
    hovermode="x unified",
    height=450
)

st.plotly_chart(
    fig_comparison,
    width="stretch"
)


# =====================================================
# 10. COUNTRY STATISTICS
# =====================================================

st.markdown("---")

st.subheader(f"Country Statistics — {selected_country}")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical Average",
    f"{country_history['life_evaluation_3year_average'].mean():.3f}"
)

col2.metric(
    "Historical Maximum",
    f"{country_history['life_evaluation_3year_average'].max():.3f}"
)

col3.metric(
    "Historical Minimum",
    f"{country_history['life_evaluation_3year_average'].min():.3f}"
)


st.markdown("---")

st.caption(
    "Source: World Happiness Report dataset | "
    "Historical period: 2011–2025, excluding 2013."
)