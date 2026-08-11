"""Report persisted GRU experiment results without retraining any model."""

from __future__ import annotations

import pandas as pd

from gru_pipeline import RESULTS_DIR, calculate_metrics


def main() -> None:
    metrics_path = RESULTS_DIR / "scenario_metrics.csv"
    predictions_path = RESULTS_DIR / "best_test_predictions.csv"
    if not metrics_path.exists() or not predictions_path.exists():
        raise SystemExit("Hasil belum tersedia. Jalankan train_gru_model.py terlebih dahulu.")

    metrics = pd.read_csv(metrics_path)
    predictions = pd.read_csv(predictions_path, parse_dates=["date"])
    recomputed = calculate_metrics(predictions["actual"].to_numpy(), predictions["prediction"].to_numpy())
    metrics.to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False)

    print("Perbandingan empat skenario:")
    print(metrics.to_string(index=False))
    print("\nMetrik model terbaik, dihitung ulang dari prediksi tersimpan:")
    for name, value in recomputed.items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
