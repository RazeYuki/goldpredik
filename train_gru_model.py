"""Train and compare four leakage-aware GRU scenarios for monthly gold forecasting."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gru_pipeline import (
    MODEL_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    SCENARIOS,
    TARGET_COLUMN,
    TIME_STEPS,
    build_supervised_sequences,
    calculate_metrics,
    chronological_split,
    load_monthly_dataset,
    scale_splits,
)


EPOCHS = 300
BATCH_SIZE = 16
PATIENCE = 30


def require_tensorflow():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as error:
        raise SystemExit("TensorFlow belum terpasang. Jalankan: pip install -r requirements.txt") from error
    return tf


def create_model(tf, time_steps: int, feature_count: int):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(time_steps, feature_count)),
            tf.keras.layers.GRU(64),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    return model


def inverse_predictions(model, sequences: np.ndarray, target_scaler) -> np.ndarray:
    scaled_prediction = model.predict(sequences, verbose=0)
    return target_scaler.inverse_transform(scaled_prediction).reshape(-1)


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    data = load_monthly_dataset()
    metric_rows: list[dict[str, object]] = []
    trained: dict[str, dict[str, object]] = {}

    for scenario_name, feature_columns in SCENARIOS.items():
        sequences, targets, target_dates = build_supervised_sequences(data, feature_columns)
        raw_splits = chronological_split(sequences, targets, target_dates)
        scaled_splits, feature_scaler, target_scaler = scale_splits(raw_splits)
        train_x, train_y, _ = scaled_splits["train"]
        validation_x, validation_y, validation_dates = scaled_splits["validation"]
        test_x, test_y, test_dates = scaled_splits["test"]

        model = create_model(tf, TIME_STEPS, len(feature_columns))
        callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )
        history = model.fit(
            train_x,
            train_y,
            validation_data=(validation_x, validation_y),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[callback],
            verbose=0,
            shuffle=False,
        )

        validation_actual = target_scaler.inverse_transform(validation_y).reshape(-1)
        test_actual = target_scaler.inverse_transform(test_y).reshape(-1)
        validation_prediction = inverse_predictions(model, validation_x, target_scaler)
        test_prediction = inverse_predictions(model, test_x, target_scaler)
        validation_metrics = calculate_metrics(validation_actual, validation_prediction)
        test_metrics = calculate_metrics(test_actual, test_prediction)

        artifact_key = scenario_name.split(" - ")[0].lower().replace(" ", "_")
        model.save(MODEL_DIR / f"{artifact_key}_gru_model.keras")
        joblib.dump(feature_scaler, MODEL_DIR / f"{artifact_key}_feature_scaler.joblib")
        joblib.dump(target_scaler, MODEL_DIR / f"{artifact_key}_target_scaler.joblib")
        pd.DataFrame(
            {"date": test_dates, "actual": test_actual, "prediction": test_prediction}
        ).to_csv(RESULTS_DIR / f"{artifact_key}_test_predictions.csv", index=False)

        metric_rows.append(
            {
                "scenario": scenario_name,
                "features": ", ".join(feature_columns),
                "time_steps": TIME_STEPS,
                "train_samples": len(train_x),
                "validation_samples": len(validation_x),
                "test_samples": len(test_x),
                "epochs_trained": len(history.history["loss"]),
                **{f"validation_{name}": value for name, value in validation_metrics.items()},
                **{f"test_{name}": value for name, value in test_metrics.items()},
            }
        )
        trained[scenario_name] = {
            "model": model,
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "feature_columns": feature_columns,
            "test_dates": test_dates,
            "test_actual": test_actual,
            "test_prediction": test_prediction,
        }
        print(f"{scenario_name}: validation MAE={validation_metrics['MAE']:.4f}, test MAE={test_metrics['MAE']:.4f}")

    metrics_table = pd.DataFrame(metric_rows).sort_values("validation_MAE").reset_index(drop=True)
    metrics_table.to_csv(RESULTS_DIR / "scenario_metrics.csv", index=False)
    best_name = str(metrics_table.iloc[0]["scenario"])
    best = trained[best_name]

    best["model"].save(MODEL_DIR / "gru_model.keras")
    joblib.dump(best["feature_scaler"], MODEL_DIR / "feature_scaler.joblib")
    joblib.dump(best["target_scaler"], MODEL_DIR / "target_scaler.joblib")
    pd.DataFrame(
        {"date": best["test_dates"], "actual": best["test_actual"], "prediction": best["test_prediction"]}
    ).to_csv(RESULTS_DIR / "best_test_predictions.csv", index=False)

    metadata = {
        "model_type": "GRU",
        "target_column": TARGET_COLUMN,
        "feature_columns": best["feature_columns"],
        "time_steps": TIME_STEPS,
        "best_scenario": best_name,
        "selection_metric": "validation_MAE",
        "dataset_date_min": data["date"].min().strftime("%Y-%m-%d"),
        "dataset_date_max": data["date"].max().strftime("%Y-%m-%d"),
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
    }
    (MODEL_DIR / "gru_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Model terbaik: {best_name}")
    print(f"Artefak tersimpan di: {MODEL_DIR}")
    print(metrics_table.to_string(index=False))


if __name__ == "__main__":
    main()
