from flask import Flask, render_template, request
import os
import traceback
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder,
    StandardScaler
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.svm import SVC, SVR

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)

from xgboost import (
    XGBClassifier,
    XGBRegressor
)


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(
    os.getcwd(),
    "uploads"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# =========================================================
# DATASET FUNCTIONS
# =========================================================

def get_datasets():

    os.makedirs(
        UPLOAD_FOLDER,
        exist_ok=True
    )

    return sorted([
        file
        for file in os.listdir(UPLOAD_FOLDER)
        if file.lower().endswith(".csv")
    ])


def load_dataset(filename):

    if not filename:
        return None

    filename = os.path.basename(
        filename
    )

    file_path = os.path.join(
        UPLOAD_FOLDER,
        filename
    )

    if not os.path.isfile(file_path):
        return None

    try:

        return pd.read_csv(
            file_path
        )

    except Exception as e:

        print(
            "Dataset loading error:",
            e
        )

        return None


# =========================================================
# TARGET DETECTION
# =========================================================

def detect_target(df):

    if (
        df is None
        or df.empty
        or len(df.columns) == 0
    ):
        return None

    common_targets = [
        "target",
        "label",
        "class",
        "output",
        "result",
        "outcome",
        "y",
        "price",
        "salary",
        "grade",
        "status"
    ]

    for column in df.columns:

        if (
            str(column)
            .strip()
            .lower()
            in common_targets
        ):

            return column

    return df.columns[-1]


# =========================================================
# PROBLEM TYPE
# =========================================================

def detect_problem_type(y):

    if y is None:
        return "Unknown"

    y = y.dropna()

    if len(y) == 0:
        return "Unknown"

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == bool
    ):

        return "Classification"

    unique_values = y.nunique()

    if unique_values <= 10:

        return "Classification"

    return "Regression"


# =========================================================
# DATASET INFORMATION
# =========================================================

def get_dataset_info(df):

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_names": [str(c) for c in df.columns],
        "data_types": {str(c): str(df[c].dtype) for c in df.columns}
    }


# =========================================================
# PREPROCESSOR
# =========================================================

def make_preprocessor(X):

    numerical_columns = (
        X.select_dtypes(
            include=["number"]
        ).columns.tolist()
    )

    categorical_columns = (
        X.select_dtypes(
            exclude=["number"]
        ).columns.tolist()
    )

    transformers = []

    if numerical_columns:

        transformers.append(
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numerical_columns
            )
        )

    if categorical_columns:

        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                ]),
                categorical_columns
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return (
        numerical_columns,
        categorical_columns,
        preprocessor
    )


# =========================================================
# TRAIN 5 MODELS
# =========================================================

def train_models(df, target, problem_type):

    data = df.dropna(subset=[target]).copy()

    if len(data) < 5:
        raise ValueError("Dataset must contain at least 5 valid rows.")

    X = data.drop(columns=[target])
    y = data[target]

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    (
        numerical_columns,
        categorical_columns,
        preprocessor
    ) = make_preprocessor(X)

    results = {}

    if problem_type == "Classification":

        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y.astype(str))

        if len(np.unique(y_encoded)) < 2:
            raise ValueError("Classification requires at least two classes.")

        class_counts = pd.Series(y_encoded).value_counts()
        use_stratify = len(class_counts) > 1 and class_counts.min() >= 2

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=0.2,
            random_state=42,
            stratify=y_encoded if use_stratify else None
        )

        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
            "XGBoost": XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric="logloss",
                n_jobs=1
            ),
            "SVM": SVC()
        }

    elif problem_type == "Regression":

        y_numeric = pd.to_numeric(y, errors="coerce")
        valid = y_numeric.notna()
        X = X.loc[valid]
        y_numeric = y_numeric.loc[valid]

        if len(X) < 5:
            raise ValueError("Not enough numeric target values for regression.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_numeric,
            test_size=0.2,
            random_state=42
        )

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
            "XGBoost": XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                objective="reg:squarederror",
                n_jobs=1
            ),
            "SVR": SVR()
        }

    else:
        raise ValueError("Unable to determine problem type.")

    for model_name, model in models.items():

        try:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            print(f"Training {model_name}...")
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            results[model_name] = {
                "model": pipeline,
                "y_test": y_test,
                "predictions": predictions
            }

            print(f"{model_name} completed.")

        except Exception as e:
            print(f"{model_name} failed:", e)

    if not results:
        raise ValueError("All models failed during training.")

    return results


# =========================================================
# EVALUATE MODELS
# =========================================================

def evaluate_models(results, problem_type):

    evaluation = []
    detailed_results = {}

    for model_name, result in results.items():

        y_true = result.get("y_test")
        predictions = result.get("predictions")

        if y_true is None or predictions is None:
            continue

        if problem_type == "Classification":

            accuracy = accuracy_score(y_true, predictions)
            precision = precision_score(y_true, predictions, average="weighted", zero_division=0)
            recall = recall_score(y_true, predictions, average="weighted", zero_division=0)
            f1 = f1_score(y_true, predictions, average="weighted", zero_division=0)
            matrix = confusion_matrix(y_true, predictions).tolist()

            detailed_results[model_name] = {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "confusion_matrix": matrix
            }

            evaluation.append({
                "Model": model_name,
                "Accuracy": float(accuracy),
                "Precision": float(precision),
                "Recall": float(recall),
                "F1 Score": float(f1)
            })

        elif problem_type == "Regression":

            mae = mean_absolute_error(y_true, predictions)
            mse = mean_squared_error(y_true, predictions)
            rmse = np.sqrt(mse)

            try:
                r2 = r2_score(y_true, predictions)
            except Exception:
                r2 = np.nan

            detailed_results[model_name] = {
                "mae": float(mae),
                "mse": float(mse),
                "rmse": float(rmse),
                "r2_score": None if np.isnan(r2) else float(r2)
            }

            evaluation.append({
                "Model": model_name,
                "MAE": float(mae),
                "MSE": float(mse),
                "RMSE": float(rmse),
                "R2 Score": None if np.isnan(r2) else float(r2)
            })

    comparison_df = pd.DataFrame(evaluation)

    if comparison_df.empty:
        return detailed_results, comparison_df, "No valid model"

    if problem_type == "Classification":
        best_model = comparison_df.loc[comparison_df["F1 Score"].idxmax(), "Model"]
    else:
        valid_r2 = comparison_df[comparison_df["R2 Score"].notna()]
        if not valid_r2.empty:
            best_model = valid_r2.loc[valid_r2["R2 Score"].idxmax(), "Model"]
        else:
            best_model = comparison_df.loc[comparison_df["RMSE"].idxmin(), "Model"]

    return detailed_results, comparison_df, best_model


# =========================================================
# RANDOM FOREST EXPERIMENTS
# =========================================================

def run_experiments(df, target, problem_type):

    data = df.dropna(subset=[target]).copy()
    X = data.drop(columns=[target])
    y = data[target]

    (
        numerical_columns,
        categorical_columns,
        preprocessor
    ) = make_preprocessor(X)

    results = []

    if problem_type == "Classification":

        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))

        class_counts = pd.Series(y).value_counts()
        use_stratify = len(class_counts) > 1 and class_counts.min() >= 2

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if use_stratify else None
        )

        for trees in [50, 100, 150, 200]:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=1))
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

            results.append({
                "Trees": trees,
                "Accuracy": float(accuracy),
                "F1 Score": float(f1)
            })

        best = max(results, key=lambda x: x["F1 Score"])

    else:

        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X = X.loc[valid]
        y = y.loc[valid]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        for trees in [50, 100, 150, 200]:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", RandomForestRegressor(n_estimators=trees, random_state=42, n_jobs=1))
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            mse = mean_squared_error(y_test, predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, predictions)

            results.append({
                "Trees": trees,
                "RMSE": float(rmse),
                "R2 Score": float(r2)
            })

        best = min(results, key=lambda x: x["RMSE"])

    return results, best


# =========================================================
# FAILURE ANALYSIS
# =========================================================

def failure_analysis(results, evaluation, best_model, problem_type):

    result = results.get(best_model)

    if not result:
        return {
            "incorrect_predictions": 0,
            "error_rate": 0,
            "imbalance_detected": False,
            "confusion_matrix": [],
            "recommendations": []
        }

    y_true = np.asarray(result["y_test"])
    predictions = np.asarray(result["predictions"])

    if problem_type == "Classification":

        incorrect = int(np.sum(y_true != predictions))
        total = len(y_true)
        error_rate = incorrect / total * 100 if total > 0 else 0

        counts = pd.Series(y_true).value_counts()
        imbalance = len(counts) > 1 and counts.max() > counts.min() * 2

        recommendations = [
            "Review incorrectly classified samples.",
            "Consider feature engineering if errors remain high."
        ]

        if imbalance:
            recommendations.append("Class imbalance detected. Consider class weighting or resampling.")

        return {
            "incorrect_predictions": incorrect,
            "error_rate": float(error_rate),
            "imbalance_detected": imbalance,
            "confusion_matrix": evaluation[best_model].get("confusion_matrix", []),
            "recommendations": recommendations
        }

    errors = np.abs(y_true - predictions)

    return {
        "incorrect_predictions": int(np.sum(errors > np.median(errors))),
        "error_rate": float(np.mean(errors) if len(errors) else 0),
        "imbalance_detected": False,
        "confusion_matrix": [],
        "recommendations": [
            "Use MAE and RMSE to understand prediction errors.",
            "Use R² Score to understand explained variation.",
            "Consider feature engineering if errors remain high."
        ]
    }


# =========================================================
# EMPTY CONTEXT
# =========================================================

def empty_context(datasets=None):

    return {
        "datasets": datasets or [],
        "selected_dataset": None,
        "columns": [],
        "dataset_info": None,
        "target_info": {},
        "target_column": None,
        "problem_type": "Unknown",
        "preprocessing_result": None,
        "trained_models": [],
        "comparison_html": None,
        "best_model": "Not available",
        "best_model_metrics": {},
        "experiment_html": None,
        "best_experiment": None,
        "failure_result": None,
        "final_summary": None,
        "error_message": None
    }


# =========================================================
# MAIN DASHBOARD
# =========================================================

@app.route("/", methods=["GET", "POST"])
def dashboard():

    datasets = get_datasets()

    if not datasets:
        context = empty_context([])
        context["error_message"] = "No CSV files found in uploads folder."
        return render_template("dashboard.html", **context)

    selected_dataset = (
        request.form.get("dataset")
        or request.args.get("dataset")
        or datasets[0]
    )

    if selected_dataset not in datasets:
        selected_dataset = datasets[0]

    df = load_dataset(selected_dataset)

    if df is None or df.empty:
        context = empty_context(datasets)
        context["selected_dataset"] = selected_dataset
        context["error_message"] = f"Could not load {selected_dataset}."
        return render_template("dashboard.html", **context)

    columns = df.columns.tolist()

    submitted_target = request.form.get("target_column")
    if submitted_target in columns:
        target_column = submitted_target
    else:
        target_column = detect_target(df)

    y = df[target_column] if target_column in df.columns else None
    problem_type = detect_problem_type(y)
    dataset_info = get_dataset_info(df)

    target_info = {
        "target_column": target_column,
        "unique_values": int(y.nunique()) if y is not None else 0,
        "missing_values": int(y.isnull().sum()) if y is not None else 0
    }

    X = df.drop(columns=[target_column])
    numerical_columns, categorical_columns, preprocessor = make_preprocessor(X)

    try:
        processed = preprocessor.fit_transform(X)
        preprocessing_result = {
            "numerical_columns": numerical_columns,
            "categorical_columns": categorical_columns,
            "original_shape": list(X.shape),
            "processed_shape": list(processed.shape)
        }
    except Exception:
        preprocessing_result = {
            "numerical_columns": numerical_columns,
            "categorical_columns": categorical_columns,
            "original_shape": list(X.shape),
            "processed_shape": ["Unavailable"]
        }

    trained_models = []
    comparison_html = None
    best_model = "Not available"
    best_model_metrics = {}
    experiment_html = None
    best_experiment = None
    failure_result = None
    final_summary = None
    error_message = None

    try:

        print("\n" + "=" * 60)
        print(f"DATASET: {selected_dataset}")
        print(f"TARGET: {target_column}")
        print(f"PROBLEM TYPE: {problem_type}")
        print("=" * 60)

        training_results = train_models(df, target_column, problem_type)
        trained_models = list(training_results.keys())

        evaluation, comparison_df, best_model = evaluate_models(training_results, problem_type)

        if not comparison_df.empty:
            comparison_html = comparison_df.round(4).to_html(
                classes="result-table",
                index=False,
                na_rep="N/A"
            )

        best_model_metrics = evaluation.get(best_model, {})

        if problem_type == "Classification":
            metric_name = "F1 Score"
            best_metric = best_model_metrics.get("f1_score")
        else:
            metric_name = "R² Score"
            best_metric = best_model_metrics.get("r2_score")
            if best_metric is None:
                metric_name = "RMSE"
                best_metric = best_model_metrics.get("rmse")

        experiment_results, best_experiment = run_experiments(df, target_column, problem_type)

        if experiment_results:
            experiment_df = pd.DataFrame(experiment_results)
            experiment_html = experiment_df.round(4).to_html(
                classes="result-table",
                index=False,
                na_rep="N/A"
            )

        failure_result = failure_analysis(training_results, evaluation, best_model, problem_type)

        final_summary = {
            "dataset": selected_dataset,
            "target": target_column,
            "problem_type": problem_type,
            "best_model": best_model,
            "metric_name": metric_name,
            "best_metric": best_metric,
            "best_experiment_trees": best_experiment.get("Trees") if isinstance(best_experiment, dict) else None
        }

        print("\nBest Model:", best_model)

    except Exception as e:
        traceback.print_exc()
        error_message = f"{type(e).__name__}: {str(e)}"

    return render_template(
        "dashboard.html",
        datasets=datasets,
        selected_dataset=selected_dataset,
        columns=columns,
        dataset_info=dataset_info,
        target_info=target_info,
        target_column=target_column,
        problem_type=problem_type,
        preprocessing_result=preprocessing_result,
        trained_models=trained_models,
        comparison_html=comparison_html,
        best_model=best_model,
        best_model_metrics=best_model_metrics,
        experiment_html=experiment_html,
        best_experiment=best_experiment,
        failure_result=failure_result,
        final_summary=final_summary,
        error_message=error_message
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
