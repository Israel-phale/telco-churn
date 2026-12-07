from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.features import RANDOM_SEED, prepare_datasets


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k_pct: float) -> float:
    """Compute precision among the top k% highest-risk predicted customers."""
    n_top = max(1, int(np.ceil(len(y_true) * k_pct)))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    return float(np.mean(y_true[top_idx]))


def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute ROC-AUC, PR-AUC, Brier score, and Precision@5%, 10%, 20%."""
    return {
        "Model": name,
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
        "PR-AUC": round(average_precision_score(y_true, y_prob), 4),
        "Brier Score": round(brier_score_loss(y_true, y_prob), 4),
        "Precision@5%": round(precision_at_k(y_true, y_prob, 0.05), 4),
        "Precision@10%": round(precision_at_k(y_true, y_prob, 0.10), 4),
        "Precision@20%": round(precision_at_k(y_true, y_prob, 0.20), 4),
    }


def train_and_evaluate(
    csv_path: str | Path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    save_dir: str | Path = "models",
) -> dict:
    """Train Dummy, Logistic Regression, and LightGBM models and evaluate on Val & Test."""
    splits = prepare_datasets(csv_path=csv_path)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    models = {
        "Majority Class (Dummy)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample_for_bin=5000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
        ),
    }

    val_results = []
    test_results = []
    fitted_models = {}
    val_probs = {}
    test_probs = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

        p_val = model.predict_proba(X_val)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]
        val_probs[name] = p_val
        test_probs[name] = p_test

        val_results.append(evaluate_predictions(name, y_val, p_val))
        test_results.append(evaluate_predictions(name, y_test, p_test))

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": fitted_models,
            "preprocessor": splits["preprocessor"],
            "feature_names": splits["feature_names"],
        },
        Path(save_dir) / "churn_models.joblib",
    )

    return {
        "splits": splits,
        "models": fitted_models,
        "val_table": pd.DataFrame(val_results),
        "test_table": pd.DataFrame(test_results),
        "val_probs": val_probs,
        "test_probs": test_probs,
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== VALIDATION SET COMPARISON ===")
    print(results["val_table"].to_string(index=False))
    print("\n=== TEST SET COMPARISON ===")
    print(results["test_table"].to_string(index=False))