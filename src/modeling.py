from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn"


def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    # Dense output is compatible with HistGradientBoostingClassifier.
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])


def train_and_evaluate(frame, output_dir="artifacts", seed=42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y = frame.drop(columns=TARGET), frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=seed, stratify=y
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, class_weight="balanced",
            random_state=seed, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, random_state=seed
        )
    }
    results, fitted = {}, {}
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocess", build_preprocessor(X_train)),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= .5).astype(int)
        results[name] = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "classification_report": classification_report(
                y_test, predictions, output_dict=True, zero_division=0
            )
        }
        fitted[name] = pipe

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best = fitted[best_name]
    joblib.dump(best, out / "churn_pipeline.joblib")
    with (out / "metrics.json").open("w") as f:
        json.dump({"selected_model": best_name, "models": results}, f, indent=2)

    RocCurveDisplay.from_estimator(best, X_test, y_test)
    plt.title(f"ROC curve — {best_name}")
    plt.tight_layout()
    plt.savefig(out / "roc_curve.png", dpi=160)
    plt.close()

    ConfusionMatrixDisplay.from_estimator(best, X_test, y_test)
    plt.title(f"Confusion matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close()

    importance = permutation_importance(
        best, X_test, y_test, n_repeats=8, random_state=seed, scoring="roc_auc"
    )
    pd.DataFrame({
        "feature": X.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values("importance_mean", ascending=False).to_csv(
        out / "permutation_importance.csv", index=False
    )
    return {"selected_model": best_name, "metrics": results}
