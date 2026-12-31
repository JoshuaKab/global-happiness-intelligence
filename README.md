# 🌍 Global Happiness Intelligence Platform

### Exploring, Understanding and Predicting Global Happiness Through Data Science and Machine Learning

An interactive data science platform analysing global happiness trends, investigating statistical relationships, identifying country clusters, predicting happiness scores and explaining machine learning predictions.

Built using Python, Machine Learning, Explainable AI and Streamlit.

[Click here to view the page](https://global-happiness-intelligence.streamlit.app/)
---

## 📌 Project Overview

The Global Happiness Intelligence Platform transforms World Happiness Report data into an interactive analytical environment.

The project explores how happiness changes across countries and over time, examines relationships between happiness and its explanatory factors, identifies groups of countries with similar profiles, and develops a predictive model to estimate future happiness scores.

The platform brings together statistical analysis, unsupervised learning, supervised machine learning and explainable AI in one application.

## 🎯 Project Objectives

- Analyse global happiness trends from 2011 to 2025.
- Compare happiness scores across countries.
- Investigate statistical relationships between happiness and explanatory indicators.
- Identify country profiles using K-Means clustering.
- Develop a machine learning model to predict happiness scores.
- Explain model predictions using SHAP.
- Simulate hypothetical changes in explanatory indicators.
- Present findings through an interactive Streamlit dashboard.

## 🖥️ Dashboard Features

### 1. Executive Overview
A global overview of happiness indicators, including:
- Global average happiness.
- Year-on-year changes.
- Highest and lowest happiness scores.
- Country rankings.
- Global happiness map.
- Historical trends.

### 2. Global Happiness Explorer
Explore happiness scores by year and country, investigate country rankings, and analyse historical patterns.

### 3. Country Comparison
Compare multiple countries using happiness scores, explanatory indicators and historical trends.

### 4. Statistical Analysis
Investigate relationships between happiness and explanatory factors using:
- Pearson correlation.
- Spearman correlation.
- Statistical significance testing.
- False Discovery Rate correction.
- Yearly correlation analysis.
- Scatterplots and regression analysis.

### 5. Happiness Clustering
Apply K-Means clustering to identify countries with similar explanatory indicator profiles.

Includes:
- Cluster evaluation.
- Silhouette analysis.
- Davies-Bouldin index.
- Principal Component Analysis (PCA).
- Cluster profiling.
- Country-level exploration.

### 6. Predictive Intelligence
Predict happiness scores using a trained Linear Regression model.

Includes:
- Model performance comparison.
- Actual versus predicted values.
- Prediction errors.
- Annual model performance.
- Country-level error analysis.

### 7. Explainable AI
Use SHAP (SHapley Additive exPlanations) to investigate how individual features contribute to model predictions.

### 8. Happiness Scenario Simulator
Explore hypothetical changes in historical explanatory indicators and observe how the fitted model's predictions respond.

**Important:** Scenario simulations measure model sensitivity. They do not establish causal relationships or predict the real-world effects of public policy.

### 9. Methodology Documentation
Explore the dataset, analytical methods, modelling approach, technical architecture and project limitations.

---

## 📊 Dataset Overview

The project uses World Happiness Report data covering 2011–2025.

| Dataset | Observations | Columns |
|---|---:|---:|
| Historical happiness | 2,116 | 4 |
| Statistical analysis | 1,013 | 10 |
| Country clustering | 145 | 14 |
| Model predictions | 284 | 6 |
| Training predictors | 563 | 7 |
| Testing predictors | 284 | 7 |

The dataset includes:
- Country and year.
- Life evaluation (three-year average).
- Log GDP per capita contribution.
- Social support contribution.
- Healthy life expectancy contribution.
- Freedom contribution.
- Generosity contribution.
- Perceptions of corruption contribution.

The explanatory indicators represent contributions to the happiness score decomposition. They should not be interpreted as independent raw measurements.

## 📈 Machine Learning Methodology

### Prediction Objective

Predict current happiness scores using previous-year happiness scores and explanatory indicators.

### Feature Engineering

The model uses seven predictors:

1. Previous life evaluation.
2. Previous GDP contribution.
3. Previous social support contribution.
4. Previous healthy life expectancy contribution.
5. Previous freedom contribution.
6. Previous generosity contribution.
7. Previous corruption contribution.

Lagged features help avoid direct leakage from same-year happiness decomposition components.

### Train-Test Strategy

A chronological split was used.

| Dataset | Period | Observations |
|---|---|---:|
| Training | 2020–2023 | 563 |
| Testing | 2024–2025 | 284 |

### Models Evaluated

- Persistence Baseline.
- Linear Regression.
- Random Forest Regressor.
- XGBoost Regressor.

### Model Performance

The Linear Regression model achieved the strongest test performance among the evaluated models.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.1043 | 0.1406 | 0.9852 |
| Persistence Baseline | 0.1119 | 0.1545 | 0.9822 |
| Random Forest | 0.1174 | 0.1665 | 0.9793 |
| XGBoost | 0.1320 | 0.1854 | 0.9743 |

**Selected model: Linear Regression**

The model achieved an MAE of approximately 0.1043 and an R² of 0.9852 on the held-out test observations.

These results should be interpreted with care because the target is a three-year average and adjacent observations can have overlapping windows. The evaluation also tests later observations for countries with historical records, rather than generalisation to entirely unseen countries.

## 🔍 Explainable AI — SHAP

SHAP was used to interpret the fitted Linear Regression model.

The analysis identified the following leading contributors to prediction magnitude:

| Feature | Relative Importance |
|---|---:|
| Previous life evaluation | 88.12% |
| Previous social support | 6.01% |
| Previous freedom | 3.23% |
| Previous corruption | 0.89% |
| Previous GDP | 0.72% |
| Previous generosity | 0.60% |
| Previous healthy life expectancy | 0.43% |

Previous life evaluation dominates the model's predictions, indicating strong persistence in the historical happiness scores.

These values describe the fitted model's behaviour, not causal effects or the fundamental importance of each factor to human happiness.

## 🌐 Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Statistical Analysis | SciPy, Statsmodels |
| Visualisation | Plotly, Matplotlib |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
happiness_intelligence_dashboard/
│
├── app.py
├── README.md
├── requirements.txt
├── validate_project.py
├── .gitignore
│
├── assets/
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
└── pages/
    ├── 1_Global_Happiness_Explorer.py
    ├── 2_Country_Comparison.py
    ├── 3_Statistical_Analysis.py
    ├── 4_Happiness_Clustering.py
    ├── 5_Predictive_Intelligence.py
    ├── 6_Explainable_AI.py
    ├── 7_Happiness_Scenario_Simulator.py
    └── 8_Methodology_Documentation.py
```

## ⚙️ Installation and Setup

### Prerequisites

- Python.
- Git.
- pip.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/global-happiness-intelligence.git
```

### 2. Navigate to the project folder

```bash
cd global-happiness-intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows CMD:

```cmd
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app.py
```

Open the local address displayed by Streamlit, normally:

```text
http://localhost:8501
```

## 🧪 Project Validation

The project includes a validation script:

```bash
python validate_project.py
```

It checks:
- Required project files.
- Dataset integrity.
- Missing values.
- Prediction consistency.
- Saved model loading.
- Model performance consistency.
- Clustering outputs.
- Python syntax.

The completed local validation reported:

**0 errors and 0 warnings.**

## ⚠️ Limitations and Considerations

1. The explanatory variables are score decomposition contributions, not independent causal measurements.
2. Correlation does not establish causation.
3. The happiness target is a three-year average, so adjacent observations can overlap.
4. The machine learning evaluation uses a chronological holdout but does not establish performance on entirely unseen countries.
5. Cluster assignments describe similarities across selected explanatory dimensions, not absolute country quality.
6. SHAP values explain the fitted model, not the causes of happiness.
7. Scenario simulations are hypothetical model sensitivity exercises, not causal policy forecasts.
8. Further rolling-origin validation would strengthen confidence in future predictive performance.

## 🚀 Future Improvements

Potential extensions include:

- Rolling-origin model validation.
- Additional forecasting algorithms.
- Expanded feature engineering.
- More advanced country segmentation.
- Additional interactive visualisations.
- Automated dataset updates.
- Model monitoring and performance tracking.
- Expanded scenario analysis.

## 👨‍💻 Project Purpose

This project demonstrates an end-to-end data science workflow, from dataset preparation and exploratory analysis to statistical investigation, machine learning, explainability and interactive application development.

It was developed as a practical portfolio project to demonstrate the application of data science and machine learning to a real-world global research topic.

---

**Global Happiness Intelligence Platform**

*Turning Global Happiness Data into Actionable Insights.*

Built with Python, Machine Learning and Streamlit.
