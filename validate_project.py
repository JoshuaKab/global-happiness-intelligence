import pandas as pd
import numpy as np
import joblib
import compileall

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
PAGES_DIR = BASE_DIR / "pages"


print("\nGLOBAL HAPPINESS INTELLIGENCE")
print("PROJECT VALIDATION")
print("=" * 60)


errors = []
warnings = []


def check(condition, success_message, error_message):

    if condition:
        print(f"[PASS] {success_message}")
    else:
        print(f"[FAIL] {error_message}")
        errors.append(error_message)


# =====================================================
# 2. VALIDATE PROJECT FILES
# =====================================================

print("\n1. PROJECT FILE VALIDATION")

required_files = [

    "app.py",

    "requirements.txt",

    "data/happiness_historical.csv",

    "data/happiness_analysis.csv",

    "data/happiness_clusters.csv",

    "data/happiness_predictions.csv",

    "data/X_train.csv",

    "data/X_test.csv",

    "models/linear_happiness_model.pkl",

    "pages/1_Global_Happiness_Explorer.py",

    "pages/2_Country_Comparison.py",

    "pages/3_Statistical_Analysis.py",

    "pages/4_Happiness_Clustering.py",

    "pages/5_Predictive_Intelligence.py",

    "pages/6_Explainable_AI.py",

    "pages/7_Happiness_Scenario_Simulator.py",

    "pages/8_Methodology_Documentation.py"

]


for file in required_files:

    file_path = BASE_DIR / file

    check(
        file_path.exists(),
        f"Found: {file}",
        f"Missing: {file}"
    )


# =====================================================
# 3. LOAD DATASETS
# =====================================================

print("\n2. DATASET VALIDATION")


try:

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

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )

    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv"
    )

    print("[PASS] All datasets loaded successfully")

except Exception as e:

    print("[FAIL] Dataset loading error:", e)

    raise SystemExit(1)


dataset_summary = {

    "Historical": historical,

    "Analysis": analysis,

    "Clustering": clusters,

    "Predictions": predictions,

    "Training": X_train,

    "Testing": X_test

}


for name, data in dataset_summary.items():

    print(
        f"{name}: {data.shape[0]:,} rows × "
        f"{data.shape[1]} columns"
    )


check(
    len(historical) == 2116,
    "Historical dataset contains 2,116 rows",
    "Unexpected historical dataset row count"
)


check(
    len(analysis) == 1013,
    "Analysis dataset contains 1,013 rows",
    "Unexpected analysis dataset row count"
)


check(
    len(predictions) == 284,
    "Prediction dataset contains 284 rows",
    "Unexpected prediction dataset row count"
)


check(
    len(X_train) == 563,
    "Training dataset contains 563 rows",
    "Unexpected training dataset row count"
)


check(
    len(X_test) == 284,
    "Testing dataset contains 284 rows",
    "Unexpected testing dataset row count"
)


# =====================================================
# 4. DATA QUALITY VALIDATION
# =====================================================

print("\n3. DATA QUALITY VALIDATION")


check(
    not historical.isna().any().any(),
    "Historical dataset has no missing values",
    "Historical dataset contains missing values"
)


check(
    not analysis.isna().any().any(),
    "Analysis dataset has no missing values",
    "Analysis dataset contains missing values"
)


check(
    not clusters.isna().any().any(),
    "Clustering dataset has no missing values",
    "Clustering dataset contains missing values"
)


check(
    not X_train.isna().any().any(),
    "Training predictors have no missing values",
    "Training predictors contain missing values"
)


check(
    not X_test.isna().any().any(),
    "Testing predictors have no missing values",
    "Testing predictors contain missing values"
)


# =====================================================
# 5. VALIDATE PREDICTION DATA
# =====================================================

print("\n4. PREDICTION DATA VALIDATION")


prediction_columns = [

    "country_name",

    "year",

    "Actual_Happiness",

    "Predicted_Happiness",

    "Prediction_Error",

    "Absolute_Error"

]


for column in prediction_columns:

    check(
        column in predictions.columns,
        f"Prediction column found: {column}",
        f"Missing prediction column: {column}"
    )


if all(
    column in predictions.columns
    for column in prediction_columns
):

    calculated_error = (
        predictions["Actual_Happiness"]
        -
        predictions["Predicted_Happiness"]
    )

    calculated_absolute_error = calculated_error.abs()

    check(
        np.allclose(
            calculated_error,
            predictions["Prediction_Error"],
            atol=1e-6
        ),
        "Prediction errors are consistent",
        "Prediction error calculation mismatch"
    )

    check(
        np.allclose(
            calculated_absolute_error,
            predictions["Absolute_Error"],
            atol=1e-6
        ),
        "Absolute prediction errors are consistent",
        "Absolute prediction error mismatch"
    )


# =====================================================
# 6. MODEL VALIDATION
# =====================================================

print("\n5. MACHINE LEARNING MODEL VALIDATION")


try:

    model = joblib.load(
        MODEL_DIR / "linear_happiness_model.pkl"
    )

    print("[PASS] Linear Regression model loaded")

except Exception as e:

    print("[FAIL] Model loading error:", e)

    raise SystemExit(1)


check(
    list(X_train.columns) == list(X_test.columns),
    "Training and testing features match",
    "Training and testing feature columns do not match"
)


if hasattr(model, "named_steps"):

    print(
        "[PASS] Model pipeline steps:",
        list(model.named_steps.keys())
    )

    check(
        list(model.named_steps.keys()) == [
            "scaler",
            "regressor"
        ],
        "Expected scaler and regressor steps found",
        "Unexpected model pipeline structure"
    )


# =====================================================
# 7. MODEL PREDICTION VALIDATION
# =====================================================

print("\n6. MODEL PREDICTION VALIDATION")


model_predictions = model.predict(X_test)

check(
    len(model_predictions) == len(predictions),
    "Model and exported prediction row counts match",
    "Model and exported prediction row counts differ"
)


if len(model_predictions) == len(predictions):

    prediction_difference = np.max(
        np.abs(
            model_predictions
            -
            predictions["Predicted_Happiness"].values
        )
    )

    print(
        "Maximum prediction difference:",
        round(prediction_difference, 8)
    )

    check(
        np.allclose(
            model_predictions,
            predictions["Predicted_Happiness"].values,
            atol=1e-5
        ),
        "Saved model reproduces exported predictions",
        "Saved model predictions do not match exported results"
    )


# =====================================================
# 8. CALCULATE MODEL METRICS
# =====================================================

print("\n7. MODEL PERFORMANCE VALIDATION")


actual = predictions["Actual_Happiness"]

predicted = predictions["Predicted_Happiness"]


mae = mean_absolute_error(
    actual,
    predicted
)


rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)


r2 = r2_score(
    actual,
    predicted
)


print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")


check(
    abs(mae - 0.1043) < 0.005,
    "MAE is consistent with notebook results",
    "MAE differs significantly from notebook results"
)


check(
    abs(rmse - 0.1406) < 0.005,
    "RMSE is consistent with notebook results",
    "RMSE differs significantly from notebook results"
)


# =====================================================
# 9. VALIDATE CLUSTERING DATA
# =====================================================

print("\n8. CLUSTERING VALIDATION")


check(
    "Final_Cluster" in clusters.columns,
    "Final cluster column exists",
    "Final_Cluster column is missing"
)


if "Final_Cluster" in clusters.columns:

    print(
        "\nCluster distribution:"
    )

    print(
        clusters["Final_Cluster"].value_counts().sort_index()
    )

    check(
        clusters["Final_Cluster"].nunique() == 2,
        "Two final clusters found",
        "Unexpected number of clusters"
    )


# =====================================================
# 10. VALIDATE PYTHON SYNTAX
# =====================================================

print("\n9. PYTHON SYNTAX VALIDATION")


# 9. PYTHON SYNTAX VALIDATION

print("\n9. PYTHON SYNTAX VALIDATION")

python_files = [
    BASE_DIR / "app.py",
    *list((BASE_DIR / "pages").glob("*.py"))
]

syntax_errors = []

for file_path in python_files:

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            source_code = file.read()

        compile(source_code, str(file_path), "exec")

        print(f"[PASS] Syntax valid: {file_path.name}")

    except SyntaxError as error:

        syntax_errors.append(file_path.name)

        print(
            f"[FAIL] Syntax error in {file_path.name}: "
            f"Line {error.lineno}: {error.msg}"
        )

if not syntax_errors:
    print("[PASS] All dashboard Python files passed syntax validation")
else:
    print(f"[FAIL] {len(syntax_errors)} Python files contain syntax errors")



# =====================================================
# 11. FINAL REPORT
# =====================================================

print("\n" + "=" * 60)

print("PROJECT VALIDATION SUMMARY")

print("=" * 60)

print("Total errors:", len(errors))

print("Total warnings:", len(warnings))


if len(errors) == 0:

    print("\nSUCCESS: PROJECT VALIDATION PASSED")

    print(
        "Your project is ready for interactive dashboard testing."
    )

else:

    print("\nVALIDATION FAILED")

    print("\nIssues requiring attention:")

    for error in errors:

        print("-", error)


print("\n" + "=" * 60)