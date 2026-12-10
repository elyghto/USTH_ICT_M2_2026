from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_data, split_features_target
from src.features import build_preprocessor


def train_model(
    model_path: str | Path = "models/churn_baseline.joblib",
    test_size: float = 0.20,
    random_state: int = 42,
) -> Pipeline:
    """Train the churn baseline pipeline and save it with joblib."""
    df = load_data(random_state=random_state)
    X, y = split_features_target(df)

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])

    pipeline.fit(X_train, y_train)

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    return pipeline


if __name__ == "__main__":
    train_model()
    print("Model saved to models/churn_baseline.joblib")
