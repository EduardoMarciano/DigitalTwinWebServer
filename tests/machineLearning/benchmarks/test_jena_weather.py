"""Tests for the Jena Climate benchmark adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from machineLearning.benchmarks import jena_weather
from machineLearning.data import PredictionInput, WindowDataset


def hourly_frame(row_count: int = 100) -> pd.DataFrame:
    timestamps = pd.date_range("2020-01-01", periods=row_count, freq="h")
    values = np.arange(row_count, dtype=float)
    seconds = timestamps.map(pd.Timestamp.timestamp).to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "day_sin": np.sin(seconds * 2.0 * np.pi / 86400.0),
            "day_cos": np.cos(seconds * 2.0 * np.pi / 86400.0),
            "temperature": values,
            "relative_humidity": values + 20.0,
            "pressure": values + 1000.0,
        }
    )


class FakePersistence:
    name = "persistence"

    def train(self, dataset: WindowDataset) -> None:
        self.trained_group = dataset.group

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        return dataset.state_sequences[:, -1, :][:, [0, 2]]

    def parameters(self) -> dict[str, object]:
        return {"model": self.name}


class FakeValidationModel(FakePersistence):
    name = "validation_model"
    uses_validation_data = True

    def train(
        self,
        dataset: WindowDataset,
        validation_dataset: WindowDataset | None = None,
    ) -> None:
        self.trained_group = dataset.group
        self.validation_group = (
            validation_dataset.group if validation_dataset is not None else None
        )


def test_creates_next_step_multitarget_windows() -> None:
    dataset = jena_weather.create_window_dataset(
        hourly_frame(10), lookback_windows=3, group="benchmark_train"
    )

    assert dataset.sample_count == 7
    assert dataset.static_features.shape == (7, 2)
    assert dataset.state_sequences.shape == (7, 3, 3)
    assert dataset.targets.shape == (7, 2)
    assert dataset.static_feature_names == ("day_sin", "day_cos")
    assert dataset.state_feature_names == (
        "temperature",
        "relative_humidity",
        "pressure",
    )
    assert dataset.target_names == ("temperature_t_plus_1", "pressure_t_plus_1")
    assert dataset.target_state_feature_names == ("temperature", "pressure")
    np.testing.assert_array_equal(dataset.state_sequences[0, :, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(dataset.targets[0], [3.0, 1003.0])
    assert dataset.group == "benchmark_train"


def test_distributes_limited_windows_across_the_complete_period() -> None:
    dataset = jena_weather.create_window_dataset(
        hourly_frame(100),
        lookback_windows=3,
        group="benchmark_train",
        max_samples=5,
    )

    assert dataset.sample_count == 5
    np.testing.assert_array_equal(dataset.targets[0], [3.0, 1003.0])
    np.testing.assert_array_equal(dataset.targets[-1], [99.0, 1099.0])


def test_predicts_a_configurable_future_horizon() -> None:
    dataset = jena_weather.create_window_dataset(
        hourly_frame(10),
        lookback_windows=3,
        group="benchmark_train",
        horizon_windows=4,
    )

    assert dataset.sample_count == 4
    np.testing.assert_array_equal(dataset.state_sequences[0, :, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(dataset.targets[0], [6.0, 1006.0])


def test_splits_rows_chronologically_before_windowing() -> None:
    splits = jena_weather.chronological_splits(hourly_frame())

    assert [len(frame) for frame in splits.values()] == [70, 20, 10]
    assert splits["benchmark_train"].iloc[-1]["temperature"] == 69.0
    assert splits["benchmark_validation"].iloc[0]["temperature"] == 70.0
    assert splits["benchmark_test"].iloc[0]["temperature"] == 90.0


def test_calculates_original_and_normalized_metrics() -> None:
    actual = np.asarray([[1.0, 100.0], [3.0, 104.0]])
    predicted = np.asarray([[2.0, 102.0], [2.0, 102.0]])

    result = jena_weather.metrics(actual, predicted)

    assert result["by_target"]["temperature_t_plus_1"]["mae"] == 1.0
    assert result["by_target"]["pressure_t_plus_1"]["rmse"] == 2.0
    assert result["mean_normalized_mae"] == 1.0


def test_loads_official_columns_and_hourly_subsamples(tmp_path: Path) -> None:
    raw_count = 606
    timestamps = pd.date_range("2020-01-01", periods=raw_count, freq="10min")
    csv_path = tmp_path / "jena.csv"
    pd.DataFrame(
        {
            "Date Time": timestamps.strftime("%d.%m.%Y %H:%M:%S"),
            "T (degC)": np.arange(raw_count),
            "rh (%)": np.arange(raw_count) + 10,
            "p (mbar)": np.arange(raw_count) + 1000,
        }
    ).to_csv(csv_path, index=False)

    frame = jena_weather.load_hourly_frame(csv_path, max_rows=100)

    assert len(frame) == 100
    assert frame.iloc[0]["temperature"] == 5.0
    assert frame.iloc[1]["temperature"] == 11.0


def test_rejects_invalid_adapter_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lookback"):
        jena_weather.create_window_dataset(hourly_frame(), 0, "train")
    with pytest.raises(ValueError, match="horizon"):
        jena_weather.create_window_dataset(
            hourly_frame(), 2, "train", horizon_windows=0
        )

    csv_path = tmp_path / "invalid.csv"
    pd.DataFrame({"Date Time": ["01.01.2020 00:00:00"]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        jena_weather.load_hourly_frame(csv_path, None)


def test_resolves_keras_three_extraction_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extracted = tmp_path / "jena_climate_2009_2016_extracted"
    extracted.mkdir()
    expected = extracted / "jena_climate_2009_2016.csv"
    expected.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(
        jena_weather.keras.utils,
        "get_file",
        lambda **kwargs: str(extracted),
    )

    assert jena_weather.download_dataset(tmp_path) == expected


def test_runs_models_and_writes_separate_benchmark_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_count = 1200
    timestamps = pd.date_range("2020-01-01", periods=raw_count, freq="10min")
    csv_path = tmp_path / "jena.csv"
    values = np.arange(raw_count, dtype=float)
    pd.DataFrame(
        {
            "Date Time": timestamps.strftime("%d.%m.%Y %H:%M:%S"),
            "T (degC)": values,
            "rh (%)": values + 10.0,
            "p (mbar)": values + 1000.0,
        }
    ).to_csv(csv_path, index=False)
    monkeypatch.setattr(
        jena_weather, "MODEL_CLASSES", [FakePersistence, FakeValidationModel]
    )

    output = jena_weather.run(
        tmp_path,
        lookback_windows=2,
        horizon_windows=1,
        max_rows=100,
        csv_path=csv_path,
    )

    assert output.is_dir()
    document = jena_weather.json.loads(
        (output / "results.json").read_text(encoding="utf-8")
    )
    assert document["sample_counts"] == {
        "benchmark_train": 70,
        "benchmark_validation": 20,
        "benchmark_test": 10,
    }
    assert [result["model"] for result in document["results"]] == [
        "persistence",
        "validation_model",
    ]
    assert (output / "summary.csv").is_file()
