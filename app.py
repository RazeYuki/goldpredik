"""Streamlit inference app for the persisted monthly GRU gold-price model."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

from gru_pipeline import (
    MODEL_DIR,
    RESULTS_DIR,
    TARGET_COLUMN,
    forecast_sequence,
    load_monthly_dataset,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return load_monthly_dataset()


@st.cache_resource
def load_artifacts():
    try:
        import tensorflow as tf
    except ModuleNotFoundError as error:
        raise RuntimeError("TensorFlow belum terpasang. Instal requirements proyek terlebih dahulu.") from error

    required_paths = [
        MODEL_DIR / "gru_model.keras",
        MODEL_DIR / "feature_scaler.joblib",
        MODEL_DIR / "target_scaler.joblib",
        MODEL_DIR / "gru_metadata.json",
    ]
    absent = [path.name for path in required_paths if not path.exists()]
    if absent:
        raise FileNotFoundError(
            "Artefak GRU belum tersedia: " + ", ".join(absent) + ". Jalankan train_gru_model.py terlebih dahulu."
        )

    metadata = json.loads((MODEL_DIR / "gru_metadata.json").read_text(encoding="utf-8"))
    return (
        tf.keras.models.load_model(MODEL_DIR / "gru_model.keras", compile=False),
        joblib.load(MODEL_DIR / "feature_scaler.joblib"),
        joblib.load(MODEL_DIR / "target_scaler.joblib"),
        metadata,
    )


@st.cache_data
def load_experiment_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_path = RESULTS_DIR / "scenario_metrics.csv"
    predictions_path = RESULTS_DIR / "best_test_predictions.csv"
    if not metrics_path.exists() or not predictions_path.exists():
        raise FileNotFoundError("Hasil eksperimen belum tersedia.")
    return pd.read_csv(metrics_path), pd.read_csv(predictions_path, parse_dates=["date"])


def predict_price(model, feature_scaler, target_scaler, sequence) -> float:
    feature_count = sequence.shape[-1]
    scaled = feature_scaler.transform(sequence.reshape(-1, feature_count)).reshape(sequence.shape)
    scaled_prediction = model.predict(scaled, verbose=0)
    return float(target_scaler.inverse_transform(scaled_prediction)[0, 0])


def main() -> None:
    st.set_page_config(page_title="Prediksi Harga Emas Menggunakan GRU", page_icon="📈", layout="wide")
    st.title("Prediksi Harga Emas Menggunakan GRU")
    st.caption("Forecast satu bulan ke depan menggunakan sequence harga emas, USD, dan/atau inflasi yang sudah teramati.")

    try:
        data = load_data()
        model, feature_scaler, target_scaler, metadata = load_artifacts()
        scenario_metrics, test_predictions = load_experiment_results()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        st.error(str(error))
        st.stop()

    feature_columns = list(metadata["feature_columns"])
    time_steps = int(metadata["time_steps"])
    latest = data.iloc[-1]
    overview_one, overview_two, overview_three, overview_four = st.columns(4)
    overview_one.metric("Tanggal terakhir", latest["date"].strftime("%d %B %Y"))
    overview_two.metric("Harga emas terakhir", f"USD {latest[TARGET_COLUMN]:,.2f}")
    overview_three.metric("USD terakhir", f"{latest['usd_close']:,.2f}")
    overview_four.metric("Inflasi terakhir", f"{latest['inflation_rate']:.4f}")

    st.subheader("Prediksi Harga Emas Periode Berikutnya")
    st.write(
        f"Model terbaik: **{metadata['best_scenario']}**. Sequence memakai {time_steps} bulan berurutan "
        f"dan fitur: {', '.join(feature_columns)}."
    )

    use_new_observation = st.checkbox(
        "Saya memiliki observasi lengkap untuk bulan setelah data terakhir",
        help="Nilai ini adalah observasi bulan yang sudah selesai, bukan nilai untuk bulan yang akan diprediksi.",
    )
    observation = None
    if use_new_observation:
        next_observation_date = (latest["date"] + pd.offsets.MonthEnd(1)).strftime("%B %Y")
        st.caption(f"Masukkan nilai aktual untuk {next_observation_date}. Prediksi akan dibuat untuk bulan sesudahnya.")
        input_columns = st.columns(len(feature_columns))
        observation = {}
        labels = {
            "gold_close": "Harga emas penutupan (USD)",
            "usd_close": "USD penutupan",
            "inflation_rate": "Tingkat inflasi",
        }
        for column, container in zip(feature_columns, input_columns):
            observation[column] = container.number_input(
                labels[column], value=float(latest[column]), format="%.4f", key=f"input_{column}"
            )

    if st.button("Prediksi Harga", type="primary"):
        try:
            sequence, observation_date, prediction_date = forecast_sequence(
                data, feature_columns, time_steps, observation
            )
            predicted_price = predict_price(model, feature_scaler, target_scaler, sequence)
        except ValueError as error:
            st.error(str(error))
        else:
            comparison_price = float(observation[TARGET_COLUMN]) if observation and TARGET_COLUMN in observation else float(latest[TARGET_COLUMN])
            change = predicted_price - comparison_price
            percentage = change / comparison_price * 100
            direction = "NAIK" if change > 0 else "TURUN" if change < 0 else "TETAP"
            first, second, third, fourth = st.columns(4)
            first.metric("Harga aktual terakhir", f"USD {comparison_price:,.2f}")
            second.metric("Harga prediksi", f"USD {predicted_price:,.2f}", delta=f"{change:+,.2f} USD")
            third.metric("Persentase perubahan", f"{percentage:+.2f}%")
            fourth.metric("Status", direction)
            st.info(
                f"Prediksi untuk **{prediction_date:%B %Y}** menggunakan observasi terakhir pada "
                f"**{observation_date:%B %Y}**."
            )

    st.divider()
    st.subheader("Grafik Harga Emas Historis")
    st.line_chart(data.set_index("date")[[TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "Harga emas (USD)"}), use_container_width=True)

    st.subheader("Actual vs Prediction — Model Terbaik")
    st.line_chart(
        test_predictions.set_index("date")[["actual", "prediction"]].rename(
            columns={"actual": "Aktual", "prediction": "Prediksi"}
        ),
        use_container_width=True,
    )

    st.subheader("Perbandingan Empat Skenario GRU")
    display_columns = [
        "scenario",
        "features",
        "time_steps",
        "test_MAE",
        "test_RMSE",
        "test_MAPE",
        "test_R2",
    ]
    st.dataframe(scenario_metrics.loc[:, display_columns], use_container_width=True, hide_index=True)

    with st.expander("Metodologi prediksi"):
        st.write(
            "Model tidak melakukan training ulang saat aplikasi dijalankan. Scaler dan model GRU yang disimpan "
            "hanya digunakan untuk inferensi. Sequence tidak pernah melintasi bulan yang hilang, dan nilai USD/inflasi "
            "masa depan tidak dibuat-buat."
        )


if __name__ == "__main__":
    main()
