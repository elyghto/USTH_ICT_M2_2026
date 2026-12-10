from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMN = "Churn"


def generate_churn_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic telecom customer churn dataset."""
    rng = np.random.default_rng(random_state)

    df = pd.DataFrame({
        "tenure": rng.integers(1, 73, size=n_samples),
        "MonthlyCharges": np.round(rng.uniform(20.0, 115.0, size=n_samples), 2),
        "Contract": rng.choice(
            ["Month-to-month", "One year", "Two year"],
            size=n_samples,
            p=[0.55, 0.25, 0.20],
        ),
        "InternetService": rng.choice(
            ["DSL", "Fiber optic", "No"],
            size=n_samples,
            p=[0.35, 0.45, 0.20],
        ),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
            size=n_samples,
        ),
    })

    churn_logit = (
        -1.1
        - 0.03 * df["tenure"]
        + 0.015 * df["MonthlyCharges"]
        + np.where(df["Contract"] == "Month-to-month", 0.9, -0.6)
        + np.where(df["InternetService"] == "Fiber optic", 0.35, 0.0)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-churn_logit))
    df[TARGET_COLUMN] = rng.binomial(1, churn_prob)

    df.loc[rng.choice(n_samples, size=30, replace=False), "MonthlyCharges"] = np.nan
    df.loc[rng.choice(n_samples, size=25, replace=False), "PaymentMethod"] = np.nan

    return df


def load_data(csv_path: str | Path | None = None, n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Load dataset from a CSV file if provided and existing, otherwise generate synthetic data."""
    if csv_path is not None:
        path = Path(csv_path)
        if path.exists():
            return pd.read_csv(path)
    return generate_churn_data(n_samples=n_samples, random_state=random_state)


def split_features_target(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
