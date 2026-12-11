"""Pipeline training model prediksi risiko diabetes."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "diabetes_dataset.csv"
MODEL_PATH = ROOT / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"
# 0 pada kolom ini adalah data hilang, bukan nilai nol sungguhan.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
RANDOM_STATE = 42


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, float("nan"))
    return df


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def get_importance(model: Pipeline) -> dict[str, float]:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        values = abs(estimator.coef_[0])
    total = values.sum()
    return {name: float(value / total) for name, value in zip(FEATURES, values)}


def main() -> None:
    df = load_dataset()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = build_models()
    cv_scores = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        cv_scores[name] = {"mean": float(scores.mean()), "std": float(scores.std())}
        print(f"CV 5-fold {name}: {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(cv_scores, key=lambda name: cv_scores[name]["mean"])
    best_model = models[best_name].fit(X_train, y_train)
    print(f"\nModel terbaik: {best_name}")

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": best_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "cv_scores": cv_scores,
        "feature_importance": get_importance(best_model),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
    }

    print("\nEvaluasi pada test set:")
    for key in ("accuracy", "precision", "recall", "roc_auc"):
        print(f"  {key:10s}: {metrics[key]:.4f}")
    print(f"  confusion matrix: {metrics['confusion_matrix']}")
    print("\nFeature importance:")
    for name, value in sorted(
        metrics["feature_importance"].items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {name:24s}: {value:.4f}")

    joblib.dump(best_model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nModel disimpan ke {MODEL_PATH}")
    print(f"Metrik disimpan ke {METRICS_PATH}")


if __name__ == "__main__":
    main()
