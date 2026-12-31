import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Happiness Clustering",
    page_icon="🧩",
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
        DATA_DIR / "happiness_clusters.csv"
    )

    return df


df = load_data()


# =====================================================
# 3. FEATURE DEFINITIONS
# =====================================================

cluster_features = [
    "explained_by_log_gdp_per_capita",
    "explained_by_social_support",
    "explained_by_healthy_life_expectancy",
    "explained_by_freedom_to_make_life_choices",
    "explained_by_perceptions_of_corruption"
]

feature_labels = {
    "explained_by_log_gdp_per_capita": "GDP Contribution",
    "explained_by_social_support": "Social Support",
    "explained_by_healthy_life_expectancy": "Healthy Life Expectancy",
    "explained_by_freedom_to_make_life_choices": "Freedom",
    "explained_by_perceptions_of_corruption": "Perceptions of Corruption"
}

target = "life_evaluation_3year_average"
cluster_column = "Final_Cluster"


# =====================================================
# 4. VALIDATE DATA
# =====================================================

required_columns = (
    cluster_features
    + [
        "country_name",
        target,
        cluster_column
    ]
)

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


cluster_data = df.dropna(
    subset=required_columns
).copy()

cluster_data[cluster_column] = (
    cluster_data[cluster_column].astype(int)
)


# =====================================================
# 5. HEADER
# =====================================================

st.title("🧩 Happiness Clustering & PCA Dashboard")

st.markdown(
    """
    Explore countries grouped by similarities in their
    explanatory happiness score contributions.

    Use K-Means clustering and Principal Component Analysis
    to investigate country segmentation and understand
    differences between happiness profiles.
    """
)

st.markdown("---")


# =====================================================
# 6. CLUSTER FILTER
# =====================================================

available_clusters = sorted(
    cluster_data[cluster_column].unique()
)

selected_clusters = st.multiselect(
    "Select clusters to explore",
    available_clusters,
    default=available_clusters,
    format_func=lambda x: f"Cluster {x}"
)

if not selected_clusters:
    st.warning("Please select at least one cluster.")
    st.stop()

filtered_data = cluster_data[
    cluster_data[cluster_column].isin(selected_clusters)
].copy()


# =====================================================
# 7. CLUSTER KPIs
# =====================================================

st.subheader("Cluster Overview")

cluster_counts = cluster_data[
    cluster_column
].value_counts().sort_index()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Countries",
    f"{len(cluster_data):,}"
)

col2.metric(
    "Number of Clusters",
    f"{cluster_data[cluster_column].nunique()}"
)

largest_cluster = cluster_counts.idxmax()

col3.metric(
    "Largest Cluster",
    f"Cluster {largest_cluster}",
    f"{cluster_counts.max()} countries"
)


# =====================================================
# 8. CLUSTER DISTRIBUTION
# =====================================================

st.markdown("---")

st.subheader("Country Distribution by Cluster")

distribution = (
    cluster_data[cluster_column]
    .value_counts()
    .sort_index()
    .rename_axis("Cluster")
    .reset_index(name="Countries")
)

distribution["Cluster"] = (
    "Cluster " + distribution["Cluster"].astype(str)
)

fig_distribution = px.pie(
    distribution,
    names="Cluster",
    values="Countries",
    hole=0.45,
    title="Distribution of Countries Across Clusters"
)

fig_distribution.update_layout(
    template="plotly_white",
    height=430
)

st.plotly_chart(
    fig_distribution,
    width="stretch"
)


# =====================================================
# 9. PCA ANALYSIS
# =====================================================

st.markdown("---")

st.subheader("Principal Component Analysis")

X = cluster_data[cluster_features].copy()

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_data = cluster_data[
    ["country_name", target, cluster_column]
].copy()

pca_data["PC1"] = X_pca[:, 0]

pca_data["PC2"] = X_pca[:, 1]

explained_variance = pca.explained_variance_ratio_

total_variance = explained_variance.sum()


col1, col2, col3 = st.columns(3)

col1.metric(
    "PC1 Explained Variance",
    f"{explained_variance[0] * 100:.2f}%"
)

col2.metric(
    "PC2 Explained Variance",
    f"{explained_variance[1] * 100:.2f}%"
)

col3.metric(
    "Combined Explained Variance",
    f"{total_variance * 100:.2f}%"
)


# =====================================================
# 10. PCA SCATTER PLOT
# =====================================================

fig_pca = px.scatter(
    pca_data[
        pca_data[cluster_column].isin(selected_clusters)
    ],
    x="PC1",
    y="PC2",
    color=cluster_column,
    hover_name="country_name",
    hover_data={
        target: ":.3f"
    },
    color_continuous_scale="Viridis",
    title="Country Clusters in PCA Space",
    labels={
        "PC1": f"PC1 ({explained_variance[0]*100:.1f}%)",
        "PC2": f"PC2 ({explained_variance[1]*100:.1f}%)",
        cluster_column: "Cluster"
    }
)

fig_pca.update_layout(
    template="plotly_white",
    height=600
)

st.plotly_chart(
    fig_pca,
    width="stretch"
)


# =====================================================
# 11. CLUSTER PROFILES
# =====================================================

st.markdown("---")

st.subheader("Cluster Indicator Profiles")

profile = (
    cluster_data
    .groupby(cluster_column)[cluster_features]
    .mean()
    .reset_index()
)

profile_long = profile.melt(
    id_vars=[cluster_column],
    var_name="Indicator",
    value_name="Average Contribution"
)

profile_long["Indicator"] = (
    profile_long["Indicator"].map(feature_labels)
)

fig_profile = px.bar(
    profile_long,
    x="Indicator",
    y="Average Contribution",
    color=cluster_column,
    barmode="group",
    title="Average Indicator Contributions by Cluster"
)

fig_profile.update_layout(
    template="plotly_white",
    height=500,
    xaxis_tickangle=-25
)

st.plotly_chart(
    fig_profile,
    width="stretch"
)


# =====================================================
# 12. CLUSTER HAPPINESS COMPARISON
# =====================================================

st.markdown("---")

st.subheader("Happiness Score by Cluster")

fig_happiness = px.box(
    cluster_data,
    x=cluster_column,
    y=target,
    color=cluster_column,
    points="all",
    hover_name="country_name",
    title="Distribution of Happiness Scores Within Clusters",
    labels={
        cluster_column: "Cluster",
        target: "Life Evaluation Score"
    }
)

fig_happiness.update_layout(
    template="plotly_white",
    height=500
)

st.plotly_chart(
    fig_happiness,
    width="stretch"
)


# =====================================================
# 13. CLUSTER SUMMARY TABLE
# =====================================================

st.markdown("---")

st.subheader("Cluster Summary")

summary = (
    cluster_data
    .groupby(cluster_column)
    .agg(
        Countries=("country_name", "count"),
        Average_Happiness=(target, "mean"),
        Median_Happiness=(target, "median"),
        Minimum_Happiness=(target, "min"),
        Maximum_Happiness=(target, "max")
    )
    .reset_index()
)

summary.columns = [
    "Cluster",
    "Countries",
    "Average Happiness",
    "Median Happiness",
    "Minimum Happiness",
    "Maximum Happiness"
]

st.dataframe(
    summary.round(3),
    width="stretch",
    hide_index=True
)


# =====================================================
# 14. PCA LOADINGS
# =====================================================

st.markdown("---")

st.subheader("PCA Component Loadings")

loadings = pd.DataFrame(
    pca.components_.T,
    index=[
        feature_labels[feature]
        for feature in cluster_features
    ],
    columns=["PC1", "PC2"]
)

st.dataframe(
    loadings.round(4),
    width="stretch"
)

fig_loadings = go.Figure()

for feature in loadings.index:

    fig_loadings.add_trace(
        go.Scatter(
            x=[0, loadings.loc[feature, "PC1"]],
            y=[0, loadings.loc[feature, "PC2"]],
            mode="lines+markers+text",
            text=["", feature],
            textposition="top center",
            name=feature
        )
    )

fig_loadings.update_layout(
    title="PCA Feature Loading Directions",
    xaxis_title="PC1 Loading",
    yaxis_title="PC2 Loading",
    template="plotly_white",
    height=550,
    xaxis=dict(zeroline=True),
    yaxis=dict(zeroline=True)
)

st.plotly_chart(
    fig_loadings,
    width="stretch"
)


# =====================================================
# 15. COUNTRY EXPLORER
# =====================================================

st.markdown("---")

st.subheader("Explore Countries Within Clusters")

selected_cluster = st.selectbox(
    "Select a cluster",
    available_clusters,
    format_func=lambda x: f"Cluster {x}"
)

country_cluster = cluster_data[
    cluster_data[cluster_column] == selected_cluster
].sort_values(
    target,
    ascending=False
)

st.dataframe(
    country_cluster[
        [
            "country_name",
            target
        ] + cluster_features
    ].rename(
        columns={
            "country_name": "Country",
            target: "Happiness Score",
            **feature_labels
        }
    ).round(3),
    width="stretch",
    hide_index=True
)


# =====================================================
# 16. DOWNLOAD RESULTS
# =====================================================

st.markdown("---")

st.subheader("Export Clustering Results")

st.download_button(
    "⬇️ Download Cluster Dataset",
    data=cluster_data.to_csv(index=False),
    file_name="happiness_cluster_analysis.csv",
    mime="text/csv"
)


# =====================================================
# 17. METHODOLOGY
# =====================================================

with st.expander("Clustering and PCA Methodology"):

    st.markdown(
        """
        **K-Means:** Groups countries based on similarities
        across five standardised explanatory indicators.

        **Number of clusters:** Two.

        **PCA:** Reduces the five-dimensional feature space
        into two principal components for visualisation.

        **StandardScaler:** Standardises the input features
        before PCA.

        **Important limitations:**

        - Cluster membership does not establish a country's
          overall happiness category.
        - Life evaluation is used to interpret the clusters,
          not to create them.
        - The PCA plot is a two-dimensional representation
          and may not preserve all information.
        - The decomposition indicators are score contributions,
          not direct measurements of underlying conditions.
        """
    )


# =====================================================
# 18. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Unsupervised Machine Learning"
)