from pathlib import Path

import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import load_data, split_features_target


def evaluate_model(
    model_path: str | Path = "models/churn_baseline.joblib",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, float]:
    """Evaluate the saved churn pipeline on the stratified test set."""
    df = load_data(random_state=random_state)
    X, y = split_features_target(df)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = joblib.load(model_path)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }
    return metrics


if __name__ == "__main__":
    results = evaluate_model()
    for metric_name, value in results.items():
        print(f"{metric_name}: {value:.4f}")
