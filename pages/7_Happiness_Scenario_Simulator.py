import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Happiness Scenario Simulator",
    page_icon="🎛️",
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

X_test = load_test_data()

model = load_model()


# =====================================================
# 4. VALIDATE DATA
# =====================================================

if len(df_predictions) != len(X_test):

    st.error(
        "Prediction and test datasets have different row counts."
    )

    st.stop()


if X_test.isna().any().any():

    st.error(
        "Missing values detected in the test dataset."
    )

    st.stop()


if "previous_life_evaluation" not in X_test.columns:

    st.error(
        "Previous happiness score is missing from X_test."
    )

    st.stop()


feature_columns = X_test.columns.tolist()


# =====================================================
# 5. HEADER
# =====================================================

st.title("🎛️ Happiness Scenario Simulator")

st.markdown(
    """
    Explore hypothetical changes in historical happiness
    indicators and investigate how the machine learning
    model responds.

    Select a country, adjust the indicators and compare
    the simulated prediction against the baseline.
    """
)

st.warning(
    "This is a model sensitivity simulator, not a causal "
    "forecast or a prediction of real-world policy outcomes."
)

st.markdown("---")


# =====================================================
# 6. ALIGN PREDICTION AND TEST DATA
# =====================================================

scenario_data = X_test.reset_index(drop=True).copy()

scenario_data["country_name"] = (
    df_predictions["country_name"].reset_index(drop=True)
)

scenario_data["year"] = (
    df_predictions["year"].reset_index(drop=True)
)

scenario_data["Actual_Happiness"] = (
    df_predictions["Actual_Happiness"].reset_index(drop=True)
)

scenario_data["Baseline_Prediction"] = (
    df_predictions["Predicted_Happiness"].reset_index(drop=True)
)


scenario_data["Observation_ID"] = np.arange(
    len(scenario_data)
)


# =====================================================
# 7. COUNTRY AND YEAR SELECTION
# =====================================================

st.subheader("Select Country and Year")

col1, col2 = st.columns(2)

available_countries = sorted(
    scenario_data["country_name"].unique()
)

with col1:

    selected_country = st.selectbox(
        "Select Country",
        available_countries,
        index=(
            available_countries.index("South Africa")
            if "South Africa" in available_countries
            else 0
        )
    )


country_records = scenario_data[
    scenario_data["country_name"] == selected_country
].sort_values("year")


available_years = sorted(
    country_records["year"].unique()
)


with col2:

    selected_year = st.selectbox(
        "Select Year",
        available_years
    )


selected_record = country_records[
    country_records["year"] == selected_year
].iloc[0]


observation_id = int(
    selected_record["Observation_ID"]
)


baseline_input = X_test.iloc[
    [observation_id]
].copy()


# =====================================================
# 8. BASELINE INFORMATION
# =====================================================

st.markdown("---")

st.subheader("Baseline Country Information")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Actual Happiness",
    f'{selected_record["Actual_Happiness"]:.3f}'
)

col2.metric(
    "Baseline Prediction",
    f'{selected_record["Baseline_Prediction"]:.3f}'
)

col3.metric(
    "Previous Happiness",
    f'{baseline_input["previous_life_evaluation"].iloc[0]:.3f}'
)


# =====================================================
# 9. SCENARIO CONTROLS
# =====================================================

st.markdown("---")

st.subheader("Adjust Hypothetical Indicators")

st.markdown(
    """
    Adjust the previous-year explanatory indicators below.

    The previous happiness score remains fixed so that
    the simulator isolates changes in the other indicators.
    """
)


scenario_labels = {

    "previous_explained_by_log_gdp_per_capita":
        "GDP Contribution",

    "previous_explained_by_social_support":
        "Social Support",

    "previous_explained_by_healthy_life_expectancy":
        "Healthy Life Expectancy",

    "previous_explained_by_freedom_to_make_life_choices":
        "Freedom to Make Life Choices",

    "previous_explained_by_generosity":
        "Generosity",

    "previous_explained_by_perceptions_of_corruption":
        "Perceptions of Corruption"
}


scenario_columns = [
    column
    for column in scenario_labels
    if column in feature_columns
]


missing_scenario_columns = [
    column
    for column in scenario_labels
    if column not in feature_columns
]

if missing_scenario_columns:

    st.error(
        f"Missing scenario features: {missing_scenario_columns}"
    )

    st.stop()


scenario_input = baseline_input.copy()


scenario_changes = {}


left_col, right_col = st.columns(2)


for index, feature in enumerate(scenario_columns):

    current_value = float(
        baseline_input[feature].iloc[0]
    )

    # Use training range with a small margin.
    # Expand it if the selected country's baseline
    # is outside the training range.

    minimum = float(
        X_test[feature].min()
    )

    maximum = float(
        X_test[feature].max()
    )

    margin = max(
        (maximum - minimum) * 0.10,
        0.01
    )

    minimum = min(
        minimum,
        current_value - margin
    )

    maximum = max(
        maximum,
        current_value + margin
    )

    step = max(
        (maximum - minimum) / 200,
        0.001
    )

    target_column = (
        left_col if index % 2 == 0 else right_col
    )

    with target_column:

        new_value = st.slider(

            scenario_labels[feature],

            min_value=float(minimum),

            max_value=float(maximum),

            value=float(current_value),

            step=float(step),

            key=f"scenario_{feature}"

        )


    scenario_input.loc[
        scenario_input.index[0],
        feature
    ] = new_value


    scenario_changes[feature] = {

        "Baseline": current_value,

        "Scenario": new_value,

        "Change": new_value - current_value

    }


# =====================================================
# 10. PREDICTION CALCULATION
# =====================================================

baseline_prediction = float(
    model.predict(baseline_input)[0]
)


scenario_prediction = float(
    model.predict(scenario_input)[0]
)


prediction_difference = (
    scenario_prediction - baseline_prediction
)


percentage_change = (
    (prediction_difference / baseline_prediction) * 100
    if baseline_prediction != 0
    else np.nan
)


# =====================================================
# 11. SCENARIO RESULTS
# =====================================================

st.markdown("---")

st.subheader("Scenario Results")

col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Baseline Prediction",
    f"{baseline_prediction:.4f}"
)


col2.metric(
    "Scenario Prediction",
    f"{scenario_prediction:.4f}"
)


col3.metric(
    "Predicted Difference",
    f"{prediction_difference:+.4f}"
)


col4.metric(
    "Percentage Change",
    f"{percentage_change:+.2f}%"
)


if prediction_difference > 0:

    st.success(
        "The hypothetical scenario increases the model's "
        "predicted happiness score."
    )

elif prediction_difference < 0:

    st.warning(
        "The hypothetical scenario decreases the model's "
        "predicted happiness score."
    )

else:

    st.info(
        "The hypothetical scenario produces no change "
        "in the model's predicted happiness score."
    )


# =====================================================
# 12. BASELINE VS SCENARIO CHART
# =====================================================

comparison_df = pd.DataFrame({

    "Prediction Type": [
        "Baseline",
        "Scenario"
    ],

    "Happiness Prediction": [
        baseline_prediction,
        scenario_prediction
    ]

})


fig_comparison = px.bar(

    comparison_df,

    x="Prediction Type",

    y="Happiness Prediction",

    color="Prediction Type",

    text="Happiness Prediction",

    title="Baseline vs Scenario Prediction"

)


fig_comparison.update_traces(
    texttemplate="%{text:.4f}",
    textposition="outside"
)


fig_comparison.update_layout(
    template="plotly_white",
    showlegend=False,
    height=450
)


st.plotly_chart(
    fig_comparison,
    width="stretch"
)


# =====================================================
# 13. INDICATOR CHANGES
# =====================================================

st.markdown("---")

st.subheader("Indicator Adjustments")

changes_df = pd.DataFrame.from_dict(
    scenario_changes,
    orient="index"
).reset_index()


changes_df.columns = [
    "Feature",
    "Baseline",
    "Scenario",
    "Change"
]


changes_df["Feature"] = (
    changes_df["Feature"].map(scenario_labels)
)


st.dataframe(

    changes_df.style.format({

        "Baseline": "{:.4f}",

        "Scenario": "{:.4f}",

        "Change": "{:+.4f}"

    }),

    width="stretch",

    hide_index=True

)


fig_changes = px.bar(

    changes_df,

    x="Change",

    y="Feature",

    orientation="h",

    color="Change",

    color_continuous_scale="RdBu",

    color_continuous_midpoint=0,

    title="Changes Applied to Scenario Indicators"

)


fig_changes.update_layout(
    template="plotly_white",
    height=450
)


st.plotly_chart(
    fig_changes,
    width="stretch"
)


# =====================================================
# 14. ACTUAL VS PREDICTED VS SCENARIO
# =====================================================

st.markdown("---")

st.subheader("Country Prediction Comparison")


country_comparison = pd.DataFrame({

    "Measure": [
        "Actual Happiness",
        "Baseline Prediction",
        "Scenario Prediction"
    ],

    "Happiness Score": [
        float(selected_record["Actual_Happiness"]),
        baseline_prediction,
        scenario_prediction
    ]

})


fig_country = px.bar(

    country_comparison,

    x="Measure",

    y="Happiness Score",

    color="Measure",

    text="Happiness Score",

    title=f"{selected_country} — {selected_year}"

)


fig_country.update_traces(
    texttemplate="%{text:.4f}",
    textposition="outside"
)


fig_country.update_layout(
    template="plotly_white",
    showlegend=False,
    height=450
)


st.plotly_chart(
    fig_country,
    width="stretch"
)


# =====================================================
# 15. DOWNLOAD SCENARIO
# =====================================================

st.markdown("---")

st.subheader("Export Scenario Results")


scenario_export = changes_df.copy()

scenario_export["Country"] = selected_country

scenario_export["Year"] = selected_year

scenario_export["Baseline_Prediction"] = (
    baseline_prediction
)

scenario_export["Scenario_Prediction"] = (
    scenario_prediction
)

scenario_export["Prediction_Difference"] = (
    prediction_difference
)


st.download_button(

    "⬇️ Download Scenario Analysis",

    data=scenario_export.to_csv(index=False),

    file_name=(
        f"{selected_country}_{selected_year}_scenario.csv"
    ),

    mime="text/csv"

)


# =====================================================
# 16. METHODOLOGY
# =====================================================

with st.expander("Scenario Simulator Methodology"):

    st.markdown(
        """
        ### Prediction Model

        Linear Regression trained on historical happiness
        observations.

        ### Scenario Inputs

        The simulator modifies six previous-year
        explanatory score contributions.

        ### Fixed Variable

        Previous-year happiness evaluation remains unchanged.

        ### Prediction Process

        1. Load the selected country's original predictors.
        2. Generate the baseline prediction.
        3. Modify selected explanatory indicators.
        4. Pass the modified predictors into the trained model.
        5. Compare the new prediction with the baseline.

        ### Important Limitations

        This simulator measures model sensitivity.

        It does not establish that changing an indicator
        in the real world will produce the simulated
        change in happiness.

        The explanatory variables are score decomposition
        contributions rather than independent raw
        socio-economic measurements.
        """
    )


# =====================================================
# 17. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Global Happiness Intelligence Platform | "
    "Interactive Scenario Modelling"
)