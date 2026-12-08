from pathlib import Path
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression

from src.data import RANDOM_SEED, load_raw_data, split_data
from src.evaluate import evaluate_predictions
from src.features import build_preprocessor, engineer_features


def run_training_pipeline(
    csv_path: str | Path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    artifact_path: str | Path = "models/churn_pipeline.joblib",
) -> dict:
    """Train Dummy, Logistic Regression, and Calibrated LightGBM, evaluate, and save."""
    df = engineer_features(load_raw_data(csv_path))
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_data(df)

    preprocessor = build_preprocessor(X_train_raw)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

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

    test_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        p_test = model.predict_proba(X_test)[:, 1]
        test_rows.append(evaluate_predictions(name, y_test, p_test))

    calibrated_lgbm = CalibratedClassifierCV(FrozenEstimator(models["LightGBM"]), method="sigmoid")
    calibrated_lgbm.fit(X_val, y_val)
    p_cal_test = calibrated_lgbm.predict_proba(X_test)[:, 1]
    test_rows.append(evaluate_predictions("LightGBM (Calibrated)", y_test, p_cal_test))

    median_charge = float(X_train_raw["MonthlyCharges"].median())

    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": calibrated_lgbm,
            "raw_lgbm": models["LightGBM"],
            "feature_names": preprocessor.get_feature_names_out().tolist(),
            "median_charge": median_charge,
        },
        artifact_path,
    )

    return {"test_table": pd.DataFrame(test_rows), "artifact_path": str(artifact_path)}


if __name__ == "__main__":
    out = run_training_pipeline()
    print("=== TEST SET EVALUATION ===")
    print(out["test_table"].to_string(index=False))
    print(f"\nSaved production artifact to: {out['artifact_path']}")