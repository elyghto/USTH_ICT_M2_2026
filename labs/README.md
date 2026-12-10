# Customer Churn Prediction: Baseline & Structured Project Report

## 1. Business Context & Modular Project Setup
A telecommunications provider wants to identify customers likely to leave (`Churn = 1`) versus stay (`Churn = 0`) so retention teams can act early. We built a baseline classification pipeline using `scikit-learn` and organized the code into a maintainable structure (`src/data.py`, `src/features.py`, `src/train.py`, `src/evaluate.py`, `models/churn_baseline.joblib`, `requirements.txt`, and `README.md`), executed via `python3 -m src.train` and `python3 -m src.evaluate` from the project directory.

Using a stratified train/test split (`test_size=0.20`, `random_state=42`, `stratify=y`), we trained a single `Pipeline` combining:
* **Numeric features (`tenure`, `MonthlyCharges`):** Median imputation (`SimpleImputer(strategy="median")`) and standardization (`StandardScaler()`).
* **Categorical features (`Contract`, `InternetService`, `PaymentMethod`):** Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) and one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).
* **Classifier:** `LogisticRegression` (`max_iter=1000`, `random_state=42`), saved as a fitted pipeline artifact in `models/churn_baseline.joblib` with `joblib`.

## 2. Baseline Evaluation Metrics
Evaluated on the held-out 20% test split:

| Metric | Score | Practical Meaning |
| :--- | :---: | :--- |
| **Accuracy** | `0.7025` | `70.25%` of all test customers were classified correctly |
| **Precision** | `0.6216` | `62.16%` of customers flagged as churners actually churned |
| **Recall** | `0.4726` | `47.26%` of actual churners were successfully caught |
| **F1-score** | `0.5370` | Harmonic balance between precision (`0.6216`) and recall (`0.4726`) |
| **ROC-AUC** | `0.7268` | Probability ranking ability across all classification thresholds |

*(Tip: Avoid running `cat models/churn_baseline.joblib` in the terminal—it prints raw binary `joblib` bytes; use `joblib.load("models/churn_baseline.joblib")` in Python instead.)*

## 3. Answers to Lab 1 Questions

* **Why accuracy alone may be misleading for churn prediction:** Churn datasets are typically class-imbalanced (more retained customers than churners). A trivial model predicting no churn (`0`) for everyone can still achieve high accuracy while catching `0%` of actual churners, hiding poor performance on the minority class we care most about.
* **Numeric vs. categorical features:** Numeric features represent quantitative or ordered measurements (`tenure`, `MonthlyCharges`, and `TotalCharges` when loaded as a numeric column rather than string blanks). Categorical features represent discrete non-numeric groups (`Contract`, `InternetService`, `PaymentMethod`).
* **Why `train_test_split` must happen before fitting preprocessing:** Fitting imputers, scalers, or encoders on the full dataset leaks test-set statistics into training (**data leakage**), inflating metrics. Fitting only on `X_train` and transforming `X_train` and `X_test` keeps the test set unbiased.
* **Purpose of `handle_unknown="ignore"`:** In `OneHotEncoder(handle_unknown="ignore")`, if `X_test` or production data contains a category level absent from `X_train`, it prevents a runtime error and outputs all zeros across that feature's one-hot columns for that row.
* **Consequences of low recall vs. low precision in a churn campaign:** Low recall (`0.4726` here) means missing over half of true churners (**false negatives**), leading to lost recurring revenue when customers leave unaddressed. Low precision means targeting many loyal customers who would stay (**false positives**), wasting retention budget and risking customer annoyance from unnecessary offers.
