import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Statistical Analysis",
    page_icon="📊",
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
        DATA_DIR / "happiness_analysis.csv"
    )

    return df


df = load_data()


# =====================================================
# 3. HEADER
# =====================================================

st.title("📊 Statistical Analysis Dashboard")

st.markdown(
    """
    Investigate statistical relationships between life
    evaluation and the explanatory components of happiness.

    Explore correlation strength, statistical significance,
    yearly changes and indicator relationships.
    """
)

st.markdown("---")


# =====================================================
# 4. FEATURE DEFINITIONS
# =====================================================

target = "life_evaluation_3year_average"

feature_labels = {
    "explained_by_log_gdp_per_capita": "GDP Contribution",
    "explained_by_social_support": "Social Support",
    "explained_by_healthy_life_expectancy": "Healthy Life Expectancy",
    "explained_by_freedom_to_make_life_choices": "Freedom",
    "explained_by_generosity": "Generosity",
    "explained_by_perceptions_of_corruption": "Perceptions of Corruption"
}

features = list(feature_labels.keys())

# Keep complete observations for a consistent comparison.
analysis_data = df.dropna(
    subset=[target] + features
).copy()


# =====================================================
# 5. PEARSON CORRELATION ANALYSIS
# =====================================================

st.subheader("Pearson Correlation Analysis")

correlation_results = []

for feature in features:

    correlation, p_value = pearsonr(
        analysis_data[feature],
        analysis_data[target]
    )

    correlation_results.append({
        "Indicator": feature_labels[feature],
        "Feature": feature,
        "Pearson Correlation": correlation,
        "P-Value": p_value
    })


correlation_df = pd.DataFrame(
    correlation_results
)

# FDR multiple-testing correction
correlation_df["Adjusted P-Value"] = multipletests(
    correlation_df["P-Value"],
    method="fdr_bh"
)[1]

correlation_df["Significant"] = (
    correlation_df["P-Value"] < 0.05
)

correlation_df["Significant After FDR"] = (
    correlation_df["Adjusted P-Value"] < 0.05
)


correlation_df = correlation_df.sort_values(
    "Pearson Correlation",
    ascending=False
)


# =====================================================
# 6. KPI CARDS
# =====================================================

strongest = correlation_df.iloc[0]

weakest = correlation_df.iloc[-1]

significant_count = correlation_df[
    "Significant After FDR"
].sum()


col1, col2, col3 = st.columns(3)

col1.metric(
    "Strongest Correlation",
    f"{strongest['Pearson Correlation']:.3f}",
    strongest["Indicator"]
)

col2.metric(
    "Weakest Correlation",
    f"{weakest['Pearson Correlation']:.3f}",
    weakest["Indicator"]
)

col3.metric(
    "Significant After FDR",
    f"{significant_count}/{len(features)}"
)


# =====================================================
# 7. CORRELATION BAR CHART
# =====================================================

st.markdown("---")

st.subheader("Correlation Strength")

fig_corr = px.bar(
    correlation_df,
    x="Pearson Correlation",
    y="Indicator",
    orientation="h",
    color="Pearson Correlation",
    color_continuous_scale="RdYlGn",
    text="Pearson Correlation",
    range_color=[-1, 1]
)

fig_corr.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

fig_corr.update_layout(
    template="plotly_white",
    height=450,
    coloraxis_showscale=False,
    xaxis_title="Pearson Correlation",
    yaxis_title=""
)

st.plotly_chart(
    fig_corr,
    width="stretch"
)


# =====================================================
# 8. STATISTICAL SIGNIFICANCE TABLE
# =====================================================

st.markdown("---")

st.subheader("Statistical Significance")

display_corr = correlation_df[
    [
        "Indicator",
        "Pearson Correlation",
        "P-Value",
        "Adjusted P-Value",
        "Significant",
        "Significant After FDR"
    ]
].copy()

st.dataframe(
    display_corr.round(6),
    width="stretch",
    hide_index=True
)

st.info(
    "A p-value below 0.05 indicates statistical significance "
    "under the test assumptions. Adjusted p-values use the "
    "Benjamini-Hochberg False Discovery Rate procedure."
)


# =====================================================
# 9. CORRELATION HEATMAP
# =====================================================

st.markdown("---")

st.subheader("Indicator Correlation Heatmap")

heatmap_data = analysis_data[
    features + [target]
].rename(
    columns={
        **feature_labels,
        target: "Life Evaluation"
    }
)

corr_matrix = heatmap_data.corr(
    method="pearson"
)

fig_heatmap = px.imshow(
    corr_matrix,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    aspect="auto",
    title="Pearson Correlation Matrix"
)

fig_heatmap.update_layout(
    template="plotly_white",
    height=650
)

st.plotly_chart(
    fig_heatmap,
    width="stretch"
)


# =====================================================
# 10. YEARLY CORRELATION ANALYSIS
# =====================================================

st.markdown("---")

st.subheader("Year-by-Year Correlation Trends")

yearly_results = []

for year in sorted(analysis_data["year"].unique()):

    yearly_data = analysis_data[
        analysis_data["year"] == year
    ]

    for feature in features:

        correlation, p_value = pearsonr(
            yearly_data[feature],
            yearly_data[target]
        )

        yearly_results.append({
            "Year": year,
            "Indicator": feature_labels[feature],
            "Correlation": correlation,
            "P-Value": p_value
        })


yearly_corr_df = pd.DataFrame(
    yearly_results
)

selected_indicators = st.multiselect(
    "Select indicators",
    options=list(feature_labels.values()),
    default=[
        "GDP Contribution",
        "Social Support",
        "Healthy Life Expectancy",
        "Freedom"
    ]
)

filtered_yearly = yearly_corr_df[
    yearly_corr_df["Indicator"].isin(
        selected_indicators
    )
]

fig_yearly = px.line(
    filtered_yearly,
    x="Year",
    y="Correlation",
    color="Indicator",
    markers=True,
    range_y=[-1, 1],
    title="Evolution of Correlations Over Time"
)

fig_yearly.update_layout(
    template="plotly_white",
    height=500
)

st.plotly_chart(
    fig_yearly,
    width="stretch"
)


# =====================================================
# 11. INTERACTIVE SCATTER PLOT
# =====================================================

st.markdown("---")

st.subheader("Explore Indicator Relationships")

selected_feature = st.selectbox(
    "Choose an explanatory indicator",
    features,
    format_func=lambda x: feature_labels[x]
)

fig_scatter = px.scatter(
    analysis_data,
    x=selected_feature,
    y=target,
    color="year",
    hover_name="country_name",
    trendline="ols",
    labels={
        selected_feature: feature_labels[selected_feature],
        target: "Life Evaluation Score"
    },
    title=f"{feature_labels[selected_feature]} vs Life Evaluation"
)

fig_scatter.update_layout(
    template="plotly_white",
    height=550
)

st.plotly_chart(
    fig_scatter,
    width="stretch"
)


# =====================================================
# 12. SPEARMAN CORRELATION
# =====================================================

st.markdown("---")

st.subheader("Spearman Rank Correlation")

spearman_results = []

for feature in features:

    rho, p_value = spearmanr(
        analysis_data[feature],
        analysis_data[target]
    )

    spearman_results.append({
        "Indicator": feature_labels[feature],
        "Spearman Correlation": rho,
        "P-Value": p_value
    })


spearman_df = pd.DataFrame(
    spearman_results
).sort_values(
    "Spearman Correlation",
    ascending=False
)

st.dataframe(
    spearman_df.round(6),
    width="stretch",
    hide_index=True
)


# =====================================================
# 13. DOWNLOAD RESULTS
# =====================================================

st.markdown("---")

st.subheader("Export Statistical Results")

st.download_button(
    "⬇️ Download Pearson Correlation Results",
    data=correlation_df.to_csv(index=False),
    file_name="happiness_pearson_correlations.csv",
    mime="text/csv"
)

st.download_button(
    "⬇️ Download Yearly Correlation Results",
    data=yearly_corr_df.to_csv(index=False),
    file_name="happiness_yearly_correlations.csv",
    mime="text/csv"
)


# =====================================================
# 14. METHODOLOGY
# =====================================================

with st.expander("Statistical Methodology"):

    st.markdown(
        """
        **Pearson correlation:** Measures the strength and
        direction of linear relationships.

        **Spearman correlation:** Measures the strength and
        direction of monotonic relationships using ranks.

        **P-value:** Evaluates evidence against the null
        hypothesis of zero correlation.

        **Benjamini-Hochberg FDR:** Adjusts for multiple
        hypothesis testing.

        **Important limitations:**

        - Correlation does not establish causation.
        - The indicators are score-decomposition contributions.
        - Countries are observed repeatedly across years.
        - Three-year average happiness scores can overlap.
        - Pooled observations may not be statistically independent.
        """
    )


# =====================================================
# 15. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | Statistical Analysis"
)