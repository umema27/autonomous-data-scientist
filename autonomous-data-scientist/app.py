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

    # Default:
    # Last column becomes target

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

    # Numeric columns with very few unique
    # values are usually classification targets.

    if unique_values <= 10:

        return "Classification"

    return "Regression"


# =========================================================
# DATASET INFORMATION
# =========================================================

def get_dataset_info(df):

    return {

        "rows":
            int(df.shape[0]),

        "columns":
            int(df.shape[1]),

        "missing_values":
            int(
                df.isnull()
                .sum()
                .sum()
            ),

        "duplicate_rows":
            int(
                df.duplicated()
                .sum()
            ),

        "column_names":
            [
                str(c)
                for c in df.columns
            ],

        "data_types":
            {
                str(c):
                    str(df[c].dtype)
                for c in df.columns
            }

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

    # Numerical preprocessing

    if numerical_columns:

        transformers.append(

            (
                "numerical",

                Pipeline([

                    (
                        "imputer",

                        SimpleImputer(
                            strategy="median"
                        )

                    ),

                    (
                        "scaler",

                        StandardScaler()

                    )

                ]),

                numerical_columns

            )

        )

    # Categorical preprocessing

    if categorical_columns:

        transformers.append(

            (
                "categorical",

                Pipeline([

                    (
                        "imputer",

                        SimpleImputer(
                            strategy="most_frequent"
                        )

                    ),

                    (
                        "onehot",

                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        )

                    )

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

def train_models(
    df,
    target,
    problem_type
):

    data = df.dropna(
        subset=[target]
    ).copy()

    if len(data) < 5:

        raise ValueError(
            "Dataset must contain at least 5 valid rows."
        )

    X = data.drop(
        columns=[target]
    )

    y = data[target]

    if X.shape[1] == 0:

        raise ValueError(
            "No feature columns available."
        )

    (
        numerical_columns,
        categorical_columns,
        preprocessor
    ) = make_preprocessor(X)

    results = {}

    # =====================================================
    # CLASSIFICATION
    # =====================================================

    if problem_type == "Classification":

        encoder = LabelEncoder()

        y_encoded = encoder.fit_transform(
            y.astype(str)
        )

        if len(
            np.unique(y_encoded)
        ) < 2:

            raise ValueError(
                "Classification requires at least two classes."
            )

        class_counts = (
            pd.Series(
                y_encoded
            ).value_counts()
        )

        use_stratify = (
            len(class_counts) > 1
            and class_counts