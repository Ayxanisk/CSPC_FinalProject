"""Small tests for the STEAD analysis helpers."""

import numpy as np
import pandas as pd

from src.analysis import (
    calculate_errors,
    median_snr,
    prepare_distance_data,
    prepare_snr_data,
    split_by_event,
)


def test_median_snr_reads_three_values():
    assert median_snr("[10.0, 20.0, 30.0]") == 20.0
    assert np.isnan(median_snr("not available"))


def test_prepare_distance_data_calculates_seconds():
    metadata = pd.DataFrame(
        {
            "trace_category": ["earthquake_local", "noise", "earthquake_local"],
            "source_id": ["event-a", "event-b", "event-a"],
            "source_distance_km": [100.0, 20.0, -5.0],
            "source_depth_km": [10.0, 2.0, 10.0],
            "p_arrival_sample": [100.0, 100.0, 100.0],
            "s_arrival_sample": [300.0, 200.0, 250.0],
        }
    )

    result = prepare_distance_data(metadata)

    assert len(result) == 1
    assert result.iloc[0]["sp_time_s"] == 2.0


def test_prepare_snr_data_uses_ml_earthquakes_only():
    metadata = pd.DataFrame(
        {
            "trace_category": ["earthquake_local", "earthquake_local", "noise"],
            "source_id": ["a", "b", "c"],
            "source_magnitude": [3.0, 4.0, 5.0],
            "source_magnitude_type": ["ml", "mw", "ml"],
            "source_distance_km": [50.0, 60.0, 70.0],
            "source_depth_km": [10.0, 12.0, 15.0],
            "snr_db": ["[10, 12, 14]", "[20, 22, 24]", "[30, 32, 34]"],
        }
    )

    result = prepare_snr_data(metadata)

    assert len(result) == 1
    assert result.iloc[0]["source_id"] == "a"
    assert result.iloc[0]["snr_median_db"] == 12.0


def test_group_split_never_splits_one_event_across_sets():
    data = pd.DataFrame(
        {
            "source_id": ["a", "a", "b", "b", "c", "c"],
            "distance": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    train, test = split_by_event(data, test_fraction=0.34, random_seed=7)

    assert set(train["source_id"].unique()).isdisjoint(test["source_id"].unique())
    assert len(train) + len(test) == len(data)


def test_error_calculation_matches_simple_values():
    observed = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 1.0, 3.0])

    metrics = calculate_errors(observed, predicted)

    assert abs(metrics["mae"] - 1.0 / 3.0) < 1e-12
    assert abs(metrics["rmse"] - np.sqrt(1.0 / 3.0)) < 1e-12
    assert metrics["r_squared"] > 0.0
