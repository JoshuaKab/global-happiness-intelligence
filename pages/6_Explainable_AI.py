import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap
import joblib

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Explainable AI - SHAP",
    page_icon="🧠",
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


@st.cache_data
def load_train_data():

    return pd.read_csv(
        DATA_DIR / "X_train.csv"
    )


@st.cache_data
def load_test_data():

    return pd.read_csv(
        DATA_DIR / "X_test.csv"
    )


@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_DIR / "linear_happiness_model.pkl"
    )


df_predictions = load_predictions()

X_train = load_train_data()

X_test = load_test_data()

model = load_model()


# =====================================================
# 4. VALIDATE DATA
# =====================================================

if not hasattr(model, "named_steps"):

    st.error(
        "The saved model is not the expected Linear Regression pipeline."
    )

    st.stop()


if not {"scaler", "regressor"}.issubset(model.named_steps):

    st.error(
        "The saved pipeline must contain scaler and regressor steps."
    )

    st.stop()


if list(X_train.columns) != list(X_test.columns):

    st.error(
        "Training and testing features do not match."
    )

    st.stop()


if X_train.isna().any().any() or X_test.isna().any().any():

    st.error(
        "Missing values detected in the feature datasets."
    )

    st.stop()


# =====================================================
# 5. HEADER
# =====================================================

st.title("🧠 Explainable AI — SHAP Analysis")

st.markdown(
    """
    Understand how the machine learning model generates
    happiness predictions.

    SHAP (SHapley Additive exPlanations) helps explain
    the contribution of individual features to model output.
    """
)

st.markdown("---")


# =====================================================
# 6. SHAP CALCULATION
# =====================================================

@st.cache_resource
def calculate_shap_values(
    _model,
    X_train,
    X_test
):

    scaler = _model.named_steps["scaler"]

    regressor = _model.named_steps["regressor"]

    X_train_scaled = scaler.transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    explainer = shap.LinearExplainer(
        regressor,
        X_train_scaled
    )

    shap_values = explainer(
        X_test_scaled
    )

    return shap_values


with st.spinner("Calculating SHAP values..."):

    shap_values = calculate_shap_values(
        model,
        X_train,
        X_test
    )


# =====================================================
# 7. FEATURE IMPORTANCE
# =====================================================

st.subheader("Global Feature Importance")

mean_abs_shap = np.abs(
    shap_values.values
).mean(axis=0)


feature_importance = pd.DataFrame({

    "Feature": X_test.columns,

    "Mean_Absolute_SHAP": mean_abs_shap

})


feature_importance["Importance_Percentage"] = (
    feature_importance["Mean_Absolute_SHAP"]
    / feature_importance["Mean_Absolute_SHAP"].sum()
) * 100


feature_importance = feature_importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)


feature_labels = {

    "previous_life_evaluation":
        "Previous Happiness Score",

    "previous_explained_by_log_gdp_per_capita":
        "Previous GDP Contribution",

    "previous_explained_by_social_support":
        "Previous Social Support",

    "previous_explained_by_healthy_life_expectancy":
        "Previous Healthy Life Expectancy",

    "previous_explained_by_freedom_to_make_life_choices":
        "Previous Freedom",

    "previous_explained_by_generosity":
        "Previous Generosity",

    "previous_explained_by_perceptions_of_corruption":
        "Previous Corruption Perception"
}


feature_importance["Feature_Label"] = (
    feature_importance["Feature"].map(feature_labels)
)


col1, col2, col3 = st.columns(3)


col1.metric(
    "Most Important Feature",
    feature_importance.iloc[0]["Feature_Label"]
)


col2.metric(
    "Top Feature Contribution",
    f'{feature_importance.iloc[0]["Importance_Percentage"]:.2f}%'
)


col3.metric(
    "Number of Features",
    len(feature_importance)
)


# =====================================================
# 8. FEATURE IMPORTANCE CHART
# =====================================================

fig_importance = px.bar(

    feature_importance.sort_values(
        "Mean_Absolute_SHAP"
    ),

    x="Mean_Absolute_SHAP",

    y="Feature_Label",

    orientation="h",

    color="Importance_Percentage",

    color_continuous_scale="Blues",

    text="Importance_Percentage",

    title="Mean Absolute SHAP Values"

)


fig_importance.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)


fig_importance.update_layout(
    template="plotly_white",
    height=550,
    xaxis_title="Mean Absolute SHAP Value",
    yaxis_title="Feature"
)


st.plotly_chart(
    fig_importance,
    width="stretch"
)


# =====================================================
# 9. FEATURE IMPORTANCE TABLE
# =====================================================

st.subheader("Feature Contribution Ranking")

st.dataframe(

    feature_importance[
        [
            "Feature_Label",
            "Mean_Absolute_SHAP",
            "Importance_Percentage"
        ]
    ].rename(columns={

        "Feature_Label": "Feature",

        "Mean_Absolute_SHAP": "Mean Absolute SHAP",

        "Importance_Percentage": "Importance (%)"

    }).style.format({

        "Mean Absolute SHAP": "{:.4f}",

        "Importance (%)": "{:.2f}%"

    }),

    width="stretch",

    hide_index=True

)


# =====================================================
# 10. SHAP BEESWARM PLOT
# =====================================================

st.markdown("---")

st.subheader("SHAP Beeswarm — Feature Impact Distribution")


# Use standardized values for the LinearExplainer.
# Feature names are retained for interpretation.

X_test_scaled = model.named_steps[
    "scaler"
].transform(X_test)


shap_explanation = shap.Explanation(

    values=shap_values.values,

    base_values=shap_values.base_values,

    data=X_test_scaled,

    feature_names=[
        feature_labels.get(column, column)
        for column in X_test.columns
    ]

)


fig_beeswarm = shap.plots.beeswarm(

    shap_explanation,

    max_display=7,

    show=False

)


import matplotlib.pyplot as plt


st.pyplot(
    fig_beeswarm.figure,
    width="stretch"
)


plt.close(fig_beeswarm.figure)


st.caption(
    "The horizontal position represents SHAP contribution. "
    "Positive values increase the model prediction, while "
    "negative values decrease it. Feature values are displayed "
    "in standardized units in this chart."
)


# =====================================================
# 11. INDIVIDUAL FEATURE ANALYSIS
# =====================================================

st.markdown("---")

st.subheader("Individual Feature Analysis")


selected_feature = st.selectbox(

    "Select a feature",

    feature_importance["Feature"].tolist(),

    format_func=lambda x: feature_labels.get(x, x)

)


feature_index = list(X_test.columns).index(
    selected_feature
)


feature_values = X_test[selected_feature].values

feature_shap_values = shap_values.values[
    :, feature_index
]


feature_effect_df = pd.DataFrame({

    "Feature_Value": feature_values,

    "SHAP_Value": feature_shap_values

})


fig_feature = px.scatter(

    feature_effect_df,

    x="Feature_Value",

    y="SHAP_Value",

    trendline="ols",

    title=f"SHAP Dependence: {feature_labels[selected_feature]}",

    labels={

        "Feature_Value": "Previous-Year Feature Value",

        "SHAP_Value": "SHAP Contribution"

    }

)


fig_feature.add_hline(
    y=0,
    line_dash="dash"
)


fig_feature.update_layout(
    template="plotly_white",
    height=500
)


st.plotly_chart(
    fig_feature,
    width="stretch"
)


# =====================================================
# 12. COUNTRY-LEVEL EXPLANATION
# =====================================================

st.markdown("---")

st.subheader("Individual Country Prediction Explanation")


if len(df_predictions) != len(X_test):

    st.error(
        "Prediction and test datasets have different row counts. "
        "Country-level explanations cannot be safely aligned."
    )

    st.stop()


# The exported prediction and X_test datasets preserve
# the same row order from the original notebook.

explanation_data = X_test.reset_index(drop=True).copy()

explanation_data["country_name"] = (
    df_predictions["country_name"].reset_index(drop=True)
)

explanation_data["year"] = (
    df_predictions["year"].reset_index(drop=True)
)

explanation_data["Actual_Happiness"] = (
    df_predictions["Actual_Happiness"].reset_index(drop=True)
)

explanation_data["Predicted_Happiness"] = (
    df_predictions["Predicted_Happiness"].reset_index(drop=True)
)


explanation_data["SHAP_Index"] = np.arange(
    len(explanation_data)
)


available_countries = sorted(
    explanation_data["country_name"].unique()
)


selected_country = st.selectbox(

    "Choose a country",

    available_countries,

    index=(

        available_countries.index("South Africa")

        if "South Africa" in available_countries

        else 0

    ),

    key="shap_country"

)


country_years = explanation_data[
    explanation_data["country_name"] == selected_country
]["year"].unique()


selected_year = st.selectbox(

    "Choose prediction year",

    sorted(country_years),

    key="shap_year"

)


selected_row = explanation_data[

    (explanation_data["country_name"] == selected_country)

    &

    (explanation_data["year"] == selected_year)

].iloc[0]


shap_index = int(
    selected_row["SHAP_Index"]
)


country_shap = shap_values.values[
    shap_index
]


country_explanation = pd.DataFrame({

    "Feature": X_test.columns,

    "SHAP_Value": country_shap

})


country_explanation["Feature_Label"] = (
    country_explanation["Feature"].map(feature_labels)
)


country_explanation = country_explanation.sort_values(
    "SHAP_Value"
)


col1, col2, col3 = st.columns(3)


col1.metric(
    "Actual Happiness",
    f'{selected_row["Actual_Happiness"]:.3f}'
)


col2.metric(
    "Predicted Happiness",
    f'{selected_row["Predicted_Happiness"]:.3f}'
)


prediction_error = (
    selected_row["Actual_Happiness"]
    -
    selected_row["Predicted_Happiness"]
)


col3.metric(
    "Prediction Error",
    f"{prediction_error:+.3f}"
)


# =====================================================
# 13. COUNTRY SHAP CONTRIBUTIONS
# =====================================================

fig_country_shap = px.bar(

    country_explanation,

    x="SHAP_Value",

    y="Feature_Label",

    orientation="h",

    color="SHAP_Value",

    color_continuous_scale="RdBu",

    color_continuous_midpoint=0,

    title=f"SHAP Contributions — {selected_country} ({selected_year})"

)


fig_country_shap.add_vline(
    x=0,
    line_dash="dash"
)


fig_country_shap.update_layout(
    template="plotly_white",
    height=500,
    xaxis_title="Contribution to Predicted Happiness",
    yaxis_title="Feature"
)


st.plotly_chart(
    fig_country_shap,
    width="stretch"
)


st.info(
    "Positive SHAP contributions increase the prediction "
    "relative to the model's baseline. Negative contributions "
    "decrease it. These values explain the model output, "
    "not real-world causal effects."
)


# =====================================================
# 14. COUNTRY EXPLANATION TABLE
# =====================================================

st.dataframe(

    country_explanation[
        [
            "Feature_Label",
            "SHAP_Value"
        ]
    ].rename(columns={

        "Feature_Label": "Feature",

        "SHAP_Value": "SHAP Contribution"

    }).sort_values(

        "SHAP Contribution",

        ascending=False

    ).style.format({

        "SHAP Contribution": "{:+.5f}"

    }),

    width="stretch",

    hide_index=True

)


# =====================================================
# 15. DOWNLOAD SHAP RESULTS
# =====================================================

st.markdown("---")

st.subheader("Download Explainability Results")


st.download_button(

    "⬇️ Download Global SHAP Importance",

    data=feature_importance.to_csv(index=False),

    file_name="happiness_shap_importance.csv",

    mime="text/csv"

)


st.download_button(

    "⬇️ Download Country SHAP Explanation",

    data=country_explanation.to_csv(index=False),

    file_name="country_shap_explanation.csv",

    mime="text/csv"

)


# =====================================================
# 16. METHODOLOGY
# =====================================================

with st.expander("SHAP Methodology and Interpretation"):

    st.markdown(
        """
        ### What is SHAP?

        SHAP stands for SHapley Additive exPlanations.

        It uses a game-theoretic approach to explain how
        individual features contribute to a model prediction.

        ### Global Explainability

        Mean absolute SHAP values measure the average
        magnitude of each feature's contribution across
        the test dataset.

        ### Local Explainability

        Individual SHAP values show how each feature
        contributes to a specific country's prediction.

        ### Important Findings

        The notebook's original SHAP analysis found:

        - Previous happiness score: approximately 88.12%.
        - Previous social support: approximately 6.01%.
        - Previous freedom: approximately 3.23%.
        - Remaining features: smaller contributions.

        ### Important Limitations

        - SHAP explains model behaviour, not causality.
        - Feature importance depends on the fitted model.
        - Previous happiness dominates because happiness
          scores show strong persistence.
        - The target uses a three-year average, meaning
          adjacent observations can overlap.
        - Correlated predictors can influence how
          contributions are distributed.
        """
    )


# =====================================================
# 17. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Explainable Artificial Intelligence"
)