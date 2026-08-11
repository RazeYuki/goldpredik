"""Shared, leakage-aware utilities for the monthly GRU forecasting project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "final_raw_dataset_latest.csv"
MODEL_DIR = BASE_DIR / "model"
RESULTS_DIR = BASE_DIR / "results"

DATE_COLUMN = "date"
TARGET_COLUMN = "gold_close"
TIME_STEPS = 6
RANDOM_SEED = 42

SCENARIOS: dict[str, list[str]] = {
    "Skenario 1 - Gold Only": ["gold_close"],
    "Skenario 2 - Gold + USD": ["gold_close", "usd_close"],
    "Skenario 3 - Gold + Inflasi": ["gold_close", "inflation_rate"],
    "Skenario 4 - Gold + USD + Inflasi": ["gold_close", "usd_close", "inflation_rate"],
}


def load_monthly_dataset() -> pd.DataFrame:
    """Load, validate, and chronologically sort the approved monthly dataset."""
    required = {DATE_COLUMN, TARGET_COLUMN, "usd_close", "inflation_rate"}
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH.name}")

    data = pd.read_csv(DATA_PATH, parse_dates=[DATE_COLUMN])
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak tersedia: {sorted(missing_columns)}")
    if data[list(required)].isna().any().any():
        raise ValueError("Kolom model mengandung missing value.")
    if data.duplicated().any():
        raise ValueError("Dataset mengandung baris duplikat.")

    data = data.sort_values(DATE_COLUMN).reset_index(drop=True)
    if not data[DATE_COLUMN].dt.is_month_end.all():
        raise ValueError("Semua observasi harus bertanggal akhir bulan.")
    if (data[TARGET_COLUMN] <= 0).any():
        raise ValueError("gold_close harus bernilai positif untuk evaluasi MAPE.")
    return data


def month_number(dates: pd.Series) -> pd.Series:
    """Return a comparable integer representation of a calendar month."""
    return dates.dt.year * 12 + dates.dt.month


def is_contiguous_monthly(dates: pd.Series) -> bool:
    """True only when every consecutive row represents the next calendar month."""
    if len(dates) < 2:
        return True
    return bool(month_number(dates).diff().iloc[1:].eq(1).all())


def build_supervised_sequences(
    data: pd.DataFrame, feature_columns: list[str], time_steps: int = TIME_STEPS
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build sequences ending at t and a gold target at t+1 without crossing date gaps."""
    selected = data[[DATE_COLUMN, TARGET_COLUMN, *feature_columns]].copy()
    selected = selected.loc[:, ~selected.columns.duplicated()]
    selected["_segment"] = month_number(selected[DATE_COLUMN]).diff().ne(1).cumsum()

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    target_dates: list[pd.Timestamp] = []
    for _, segment in selected.groupby("_segment", sort=False):
        # A segment needs six input months plus one following target month.
        if len(segment) <= time_steps:
            continue
        values = segment[feature_columns].to_numpy(dtype=np.float32)
        gold_targets = segment[TARGET_COLUMN].to_numpy(dtype=np.float32)
        dates = segment[DATE_COLUMN].to_numpy()
        for end_index in range(time_steps - 1, len(segment) - 1):
            sequences.append(values[end_index - time_steps + 1 : end_index + 1])
            targets.append(float(gold_targets[end_index + 1]))
            target_dates.append(pd.Timestamp(dates[end_index + 1]))

    if not sequences:
        raise ValueError("Tidak ada sequence valid; periksa time_steps dan kesinambungan bulan.")
    return np.stack(sequences), np.asarray(targets, dtype=np.float32).reshape(-1, 1), pd.DatetimeIndex(target_dates)


def chronological_split(
    sequences: np.ndarray, targets: np.ndarray, target_dates: pd.DatetimeIndex
) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]]:
    """Split supervised samples in chronological 70%/15%/15% partitions."""
    count = len(sequences)
    train_end = int(count * 0.70)
    validation_end = int(count * 0.85)
    if train_end == 0 or validation_end <= train_end or validation_end >= count:
        raise ValueError("Data tidak cukup untuk split train/validation/test kronologis.")

    return {
        "train": (sequences[:train_end], targets[:train_end], target_dates[:train_end]),
        "validation": (
            sequences[train_end:validation_end],
            targets[train_end:validation_end],
            target_dates[train_end:validation_end],
        ),
        "test": (sequences[validation_end:], targets[validation_end:], target_dates[validation_end:]),
    }


def scale_splits(
    splits: dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]]
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]], MinMaxScaler, MinMaxScaler]:
    """Fit scalers on training samples only, then transform every split."""
    train_sequences, train_targets, _ = splits["train"]
    feature_count = train_sequences.shape[-1]
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(train_sequences.reshape(-1, feature_count))
    target_scaler.fit(train_targets)

    scaled: dict[str, tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]] = {}
    for name, (sequences, targets, dates) in splits.items():
        flattened = sequences.reshape(-1, feature_count)
        scaled_sequences = feature_scaler.transform(flattened).reshape(sequences.shape).astype(np.float32)
        scaled_targets = target_scaler.transform(targets).astype(np.float32)
        scaled[name] = (scaled_sequences, scaled_targets, dates)
    return scaled, feature_scaler, target_scaler


def calculate_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Calculate metrics only after predictions have returned to the original scale."""
    actual = np.asarray(actual).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)
    return {
        "MAE": float(mean_absolute_error(actual, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, prediction))),
        "MAPE": float(mean_absolute_percentage_error(actual, prediction) * 100),
        "R2": float(r2_score(actual, prediction)),
    }


def next_month_end(last_date: pd.Timestamp) -> pd.Timestamp:
    """Return the closing date for the immediately following calendar month."""
    return (pd.Timestamp(last_date) + pd.offsets.MonthEnd(1)).normalize()


def forecast_sequence(
    data: pd.DataFrame,
    feature_columns: list[str],
    time_steps: int,
    observation: dict[str, float] | None = None,
) -> tuple[np.ndarray, pd.Timestamp, pd.Timestamp]:
    """Return the final valid sequence and its observation/forecast dates.

    An optional observation must be for the month immediately after the data;
    it represents values already observed in that month, never future values.
    """
    frame = data[[DATE_COLUMN, *feature_columns]].copy()
    frame = frame.loc[:, ~frame.columns.duplicated()]
    last_date = pd.Timestamp(frame[DATE_COLUMN].iloc[-1])

    if observation is not None:
        expected_date = next_month_end(last_date)
        missing = set(feature_columns).difference(observation)
        if missing:
            raise ValueError(f"Observasi terbaru belum memiliki nilai untuk: {sorted(missing)}")
        row = {DATE_COLUMN: expected_date, **{column: float(observation[column]) for column in feature_columns}}
        frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
        last_date = expected_date

    recent = frame.tail(time_steps)
    if len(recent) != time_steps or not is_contiguous_monthly(recent[DATE_COLUMN]):
        raise ValueError(
            f"Diperlukan {time_steps} observasi bulanan berurutan untuk prediksi. "
            "Jangan mengisi bulan yang hilang secara sintetis."
        )
    return recent[feature_columns].to_numpy(dtype=np.float32)[None, ...], last_date, next_month_end(last_date)
