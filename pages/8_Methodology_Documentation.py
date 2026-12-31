import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Methodology & Documentation",
    page_icon="📚",
    layout="wide"
)


# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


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


historical, analysis, clusters, predictions = load_data()


# =====================================================
# 4. HEADER
# =====================================================

st.title("📚 Methodology & Project Documentation")

st.markdown(
    """
    # Global Happiness Intelligence Platform

    An interactive data science platform combining
    statistical analysis, unsupervised learning,
    predictive modelling and explainable artificial
    intelligence to investigate global happiness.
    """
)

st.markdown("---")


# =====================================================
# 5. PROJECT OVERVIEW
# =====================================================

st.header("1. Project Overview")

st.markdown(
    """
    The Global Happiness Intelligence Platform explores
    international happiness patterns using historical
    World Happiness Report data.

    The project applies data science and machine learning
    techniques to investigate differences in national
    happiness, examine relationships between happiness
    indicators, identify country groupings and estimate
    future happiness scores.

    The platform also incorporates explainable AI and
    scenario simulation to improve the interpretability
    of machine learning predictions.
    """
)


# =====================================================
# 6. PROJECT OBJECTIVES
# =====================================================

st.subheader("Research Objectives")

objectives = [

    "Explore historical global happiness trends.",

    "Identify countries with the highest and lowest "
    "happiness evaluations.",

    "Investigate statistical associations between "
    "happiness and explanatory indicators.",

    "Identify country groupings using K-Means clustering.",

    "Apply PCA to visualize multidimensional country profiles.",

    "Develop machine learning models to predict happiness.",

    "Explain model predictions using SHAP.",

    "Build an interactive scenario simulator."

]


for objective in objectives:

    st.markdown(f"- {objective}")


# =====================================================
# 7. DATASET DESCRIPTION
# =====================================================

st.markdown("---")

st.header("2. Dataset Description")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Historical Observations",
    f"{len(historical):,}"
)

col2.metric(
    "Historical Countries",
    f"{historical['country_name'].nunique():,}"
)

col3.metric(
    "Analysis Observations",
    f"{len(analysis):,}"
)

col4.metric(
    "Prediction Observations",
    f"{len(predictions):,}"
)


st.markdown(
    """
    The dataset contains historical national life
    evaluation scores and explanatory score contributions.

    The historical dataset covers 2011–2025, with
    2013 absent from the supplied workbook.

    Driver analysis is restricted to observations with
    complete explanatory indicator data.
    """
)


st.subheader("Dataset Structure")

dataset_summary = pd.DataFrame({

    "Dataset": [

        "Historical Happiness",

        "Statistical Analysis",

        "Country Clustering",

        "Machine Learning Predictions"

    ],

    "Observations": [

        len(historical),

        len(analysis),

        len(clusters),

        len(predictions)

    ],

    "Columns": [

        historical.shape[1],

        analysis.shape[1],

        clusters.shape[1],

        predictions.shape[1]

    ]

})


st.dataframe(
    dataset_summary,
    width="stretch",
    hide_index=True
)


st.subheader("Key Variables")

variable_data = pd.DataFrame({

    "Variable": [

        "life_evaluation",

        "explained_by_log_gdp_per_capita",

        "explained_by_social_support",

        "explained_by_healthy_life_expectancy",

        "explained_by_freedom_to_make_life_choices",

        "explained_by_generosity",

        "explained_by_perceptions_of_corruption",

        "dystopia_+_residual"

    ],

    "Description": [

        "National life evaluation score.",

        "Contribution associated with log GDP per capita.",

        "Contribution associated with social support.",

        "Contribution associated with healthy life expectancy.",

        "Contribution associated with freedom to make life choices.",

        "Contribution associated with generosity.",

        "Contribution associated with perceptions of corruption.",

        "Residual component in the happiness score decomposition."

    ]

})


st.dataframe(
    variable_data,
    width="stretch",
    hide_index=True
)


st.info(
    "The explained_by variables represent contributions "
    "to the happiness score decomposition. They should "
    "not be interpreted as raw measurements of GDP, "
    "life expectancy or other underlying socio-economic "
    "conditions."
)


# =====================================================
# 8. DATA PREPARATION
# =====================================================

st.markdown("---")

st.header("3. Data Preparation")

st.markdown(
    """
    Data preparation involved the following steps:
    """
)

preparation_steps = [

    ("Data loading", "Imported the Excel workbook using Pandas."),

    ("Column standardization", "Standardized column names for consistency."),

    ("Missing-value assessment", "Investigated missing values across historical and explanatory variables."),

    ("Duplicate validation", "Checked for duplicate Year–Country observations."),

    ("Historical dataset", "Created a historical dataset containing year, country, rank and life evaluation."),

    ("Driver dataset", "Created a complete-case dataset for explanatory indicator analysis."),

    ("Feature preparation", "Prepared historical lagged features for machine learning.")

]


for step, description in preparation_steps:

    with st.expander(step):

        st.write(description)


# =====================================================
# 9. EXPLORATORY DATA ANALYSIS
# =====================================================

st.markdown("---")

st.header("4. Exploratory Data Analysis")

st.markdown(
    """
    Exploratory analysis examined the distribution of
    happiness scores, historical patterns and country
    differences.
    """
)


historical_trend = (

    historical

    .groupby("year")[
        "life_evaluation_3year_average"
    ]

    .mean()

    .reset_index()

)


fig_trend = px.line(

    historical_trend,

    x="year",

    y="life_evaluation_3year_average",

    markers=True,

    title="Historical Global Average Happiness"

)


fig_trend.update_layout(
    template="plotly_white",
    xaxis_title="Year",
    yaxis_title="Average Happiness Score"
)


st.plotly_chart(
    fig_trend,
    width="stretch"
)


latest_year = historical["year"].max()


latest_data = historical[
    historical["year"] == latest_year
]


top_countries = (

    latest_data

    .nlargest(
        10,
        "life_evaluation_3year_average"
    )

    [["country_name", "life_evaluation_3year_average"]]

)


st.subheader(f"Top 10 Countries — {latest_year}")

fig_top = px.bar(

    top_countries.sort_values(
        "life_evaluation_3year_average"
    ),

    x="life_evaluation_3year_average",

    y="country_name",

    orientation="h",

    title="Highest Happiness Scores"

)


fig_top.update_layout(
    template="plotly_white"
)


st.plotly_chart(
    fig_top,
    width="stretch"
)


# =====================================================
# 10. STATISTICAL ANALYSIS
# =====================================================

st.markdown("---")

st.header("5. Statistical Analysis")

st.markdown(
    """
    Pearson correlation was used to investigate the
    strength and direction of linear relationships
    between happiness scores and explanatory indicators.

    P-values were adjusted using the Benjamini-Hochberg
    False Discovery Rate procedure to account for
    multiple statistical tests.
    """
)


correlation_results = pd.DataFrame({

    "Indicator": [

        "Social Support",

        "GDP",

        "Healthy Life Expectancy",

        "Freedom",

        "Perceptions of Corruption",

        "Generosity"

    ],

    "Pearson Correlation": [

        0.705007,

        0.681242,

        0.660044,

        0.491357,

        0.426972,

        0.033437

    ],

    "Significant After FDR": [

        "Yes",

        "Yes",

        "Yes",

        "Yes",

        "Yes",

        "No"

    ]

})


st.dataframe(

    correlation_results.style.format({

        "Pearson Correlation": "{:.3f}"

    }),

    width="stretch",

    hide_index=True

)


fig_corr = px.bar(

    correlation_results.sort_values(
        "Pearson Correlation"
    ),

    x="Pearson Correlation",

    y="Indicator",

    orientation="h",

    color="Pearson Correlation",

    title="Pooled Pearson Correlations"

)


fig_corr.update_layout(
    template="plotly_white"
)


st.plotly_chart(
    fig_corr,
    width="stretch"
)


st.info(
    "These are observational associations. They do not "
    "establish that changes in an indicator cause changes "
    "in happiness."
)


# =====================================================
# 11. CLUSTERING AND PCA
# =====================================================

st.markdown("---")

st.header("6. Country Clustering & PCA")

st.markdown(
    """
    K-Means clustering was applied to the 2025 country
    dataset using five standardized explanatory
    score-contribution features.

    The number of clusters was investigated using
    silhouette score, Davies-Bouldin index and
    Calinski-Harabasz score.

    K=2 was selected for the final clustering model.

    PCA was used to reduce the five-dimensional feature
    space to two dimensions for visualization.
    """
)


cluster_column = "Final_Cluster"


if cluster_column in clusters.columns:

    cluster_counts = (

        clusters[cluster_column]

        .value_counts()

        .sort_index()

        .reset_index()

    )

    cluster_counts.columns = [
        "Cluster",
        "Countries"
    ]


    fig_cluster = px.bar(

        cluster_counts,

        x="Cluster",

        y="Countries",

        color="Cluster",

        title="Country Distribution Across Clusters"

    )


    fig_cluster.update_layout(
        template="plotly_white"
    )


    st.plotly_chart(
        fig_cluster,
        width="stretch"
    )


st.markdown(
    """
    **Final clustering validation:**

    - Silhouette score: 0.3364.
    - Davies-Bouldin index: 1.1468.
    - Adjusted Rand Index against the original six-feature
      clustering solution: 0.9184.

    Removing generosity improved the clustering metrics,
    while the high Adjusted Rand Index indicated strong
    agreement between the two solutions.
    """
)


st.caption(
    "Cluster labels are arbitrary identifiers. They do not "
    "represent ordered happiness categories."
)


# =====================================================
# 12. MACHINE LEARNING
# =====================================================

st.markdown("---")

st.header("7. Machine Learning & Predictive Modelling")

st.markdown(
    """
    Four predictive approaches were evaluated:

    1. Persistence Baseline.
    2. Linear Regression.
    3. Random Forest.
    4. XGBoost.

    The forecasting design used historical lagged
    explanatory variables to predict current-year
    happiness evaluations.

    The target variable was life evaluation.
    """ 
)


st.subheader("Training and Testing Strategy")


split_data = pd.DataFrame({

    "Dataset": [

        "Training",

        "Testing"

    ],

    "Years": [

        "2020–2023",

        "2024–2025"

    ],

    "Observations": [

        563,

        284

    ]

})


st.dataframe(
    split_data,
    width="stretch",
    hide_index=True
)


model_results = pd.DataFrame({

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

    "R²": [

        0.9852,

        0.9822,

        0.9793,

        0.9743

    ]

})


st.subheader("Model Performance Comparison")


st.dataframe(

    model_results.style.format({

        "MAE": "{:.4f}",

        "RMSE": "{:.4f}",

        "R²": "{:.4f}"

    }),

    width="stretch",

    hide_index=True

)


st.success(
    "Linear Regression was selected as the champion model "
    "because it achieved the lowest MAE and RMSE and the "
    "highest R² among the evaluated models."
)


# =====================================================
# 13. EXPLAINABLE AI
# =====================================================

st.markdown("---")

st.header("8. Explainable Artificial Intelligence")

st.markdown(
    """
    SHAP (SHapley Additive exPlanations) was used to
    investigate how individual input features contribute
    to the Linear Regression model's predictions.

    The analysis used mean absolute SHAP values to
    estimate global feature importance.
    """
)


shap_results = pd.DataFrame({

    "Feature": [

        "Previous Happiness",

        "Previous Social Support",

        "Previous Freedom",

        "Previous Corruption",

        "Previous GDP",

        "Previous Generosity",

        "Previous Healthy Life Expectancy"

    ],

    "Importance (%)": [

        88.1199,

        6.0142,

        3.2296,

        0.8906,

        0.7177,

        0.6009,

        0.4270

    ]

})


fig_shap = px.bar(

    shap_results.sort_values(
        "Importance (%)"
    ),

    x="Importance (%)",

    y="Feature",

    orientation="h",

    title="Global SHAP Feature Importance"

)


fig_shap.update_layout(
    template="plotly_white"
)


st.plotly_chart(
    fig_shap,
    width="stretch"
)


st.info(
    "SHAP values explain the behaviour of the fitted "
    "prediction model. They do not identify causal "
    "determinants of national happiness."
)


# =====================================================
# 14. SCENARIO SIMULATION
# =====================================================

st.markdown("---")

st.header("9. Happiness Scenario Simulator")

st.markdown(
    """
    The scenario simulator allows users to modify
    historical explanatory score contributions and
    observe how the trained model responds.

    The previous happiness score is held constant
    while the other six lagged indicators are adjusted.

    This provides a controlled sensitivity analysis
    of the model's predictions.
    """
)


# =====================================================
# 15. TECHNOLOGY STACK
# =====================================================

st.markdown("---")

st.header("10. Technology Stack")


technology = pd.DataFrame({

    "Technology": [

        "Python",

        "Pandas",

        "NumPy",

        "SciPy",

        "Statsmodels",

        "Scikit-learn",

        "XGBoost",

        "SHAP",

        "Plotly",

        "Streamlit",

        "Jupyter Notebook"

    ],

    "Purpose": [

        "Programming language",

        "Data manipulation",

        "Numerical computation",

        "Statistical testing",

        "Multiple-testing correction",

        "Machine learning and clustering",

        "Gradient boosting",

        "Model explainability",

        "Interactive visualizations",

        "Dashboard development",

        "Data science experimentation"

    ]

})


st.dataframe(
    technology,
    width="stretch",
    hide_index=True
)


# =====================================================
# 16. PROJECT LIMITATIONS
# =====================================================

st.markdown("---")

st.header("11. Research Limitations")

limitations = [

    (
        "Observational data",
        "Statistical relationships do not establish causation."
    ),

    (
        "Missing explanatory data",
        "Complete explanatory indicator coverage is limited "
        "compared with the historical happiness dataset."
    ),

    (
        "Three-year average target",
        "Overlapping target windows can contribute to "
        "strong temporal persistence."
    ),

    (
        "Repeated countries",
        "Countries appear across multiple years, so observations "
        "are not fully independent."
    ),

    (
        "Time-based test set",
        "The evaluation tests later observations for countries "
        "with historical records, not entirely unseen countries."
    ),

    (
        "Clustering limitations",
        "K-Means results depend on feature selection, scaling "
        "and the selected number of clusters."
    ),

    (
        "Scenario simulation",
        "Hypothetical changes represent model sensitivity, "
        "not guaranteed real-world policy effects."
    ),

    (
        "Forecast validation",
        "Further rolling-origin validation is recommended "
        "before operational use."
    )

]


for title, description in limitations:

    with st.expander(title):

        st.write(description)


# =====================================================
# 17. PROJECT FILE STRUCTURE
# =====================================================

st.markdown("---")

st.header("12. Project Structure")


st.code(
    """
happiness_intelligence_dashboard/
│
├── app.py
│
├── data/
│   ├── happiness_historical.csv
│   ├── happiness_analysis.csv
│   ├── happiness_clusters.csv
│   ├── happiness_predictions.csv
│   ├── X_train.csv
│   └── X_test.csv
│
├── models/
│   └── linear_happiness_model.pkl
│
├── pages/
│   ├── 1_Global_Happiness_Explorer.py
│   ├── 2_Country_Comparison.py
│   ├── 3_Statistical_Analysis.py
│   ├── 4_Happiness_Clustering.py
│   ├── 5_Predictive_Intelligence.py
│   ├── 6_Explainable_AI.py
│   ├── 7_Happiness_Scenario_Simulator.py
│   └── 8_Methodology_Documentation.py
│
├── assets/
│
└── requirements.txt
    """,
    language="text"
)


# =====================================================
# 18. DOWNLOAD ANALYTICAL DATA
# =====================================================

st.markdown("---")

st.header("13. Download Project Datasets")


download_col1, download_col2 = st.columns(2)


with download_col1:

    st.download_button(

        "Download Historical Dataset",

        data=historical.to_csv(index=False),

        file_name="happiness_historical.csv",

        mime="text/csv"

    )


with download_col2:

    st.download_button(

        "Download Statistical Dataset",

        data=analysis.to_csv(index=False),

        file_name="happiness_analysis.csv",

        mime="text/csv"

    )


download_col3, download_col4 = st.columns(2)


with download_col3:

    st.download_button(

        "Download Clustering Dataset",

        data=clusters.to_csv(index=False),

        file_name="happiness_clusters.csv",

        mime="text/csv"

    )


with download_col4:

    st.download_button(

        "Download Predictions Dataset",

        data=predictions.to_csv(index=False),

        file_name="happiness_predictions.csv",

        mime="text/csv"

    )


# =====================================================
# 19. PROJECT CONCLUSION
# =====================================================

st.markdown("---")

st.header("14. Project Conclusion")

st.markdown(
    """
    The Global Happiness Intelligence Platform demonstrates
    how data science and machine learning can be combined
    to investigate international happiness patterns.

    The project integrates exploratory analysis,
    statistical testing, unsupervised learning,
    predictive modelling and explainable AI.

    Linear Regression achieved the strongest predictive
    performance among the evaluated models.

    SHAP analysis showed that previous happiness evaluation
    was the dominant feature used by the forecasting model.

    The clustering analysis identified distinct country
    profiles based on explanatory score contributions.

    Together, these components provide an interactive
    analytical environment for exploring happiness data,
    understanding model behaviour and investigating
    hypothetical scenarios.
    """
)


# =====================================================
# 20. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Data Science Research & Interactive Analytics"
)