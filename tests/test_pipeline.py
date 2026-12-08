import numpy as np
import pytest

import analysis
import extended_analysis as ext
import synthetic


@pytest.fixture(scope="module")
def metadata():
    return synthetic.make_synthetic_metadata(n_events=150, n_noise=50, seed=1)


@pytest.fixture(scope="module")
def distance_data(metadata):
    return analysis.prepare_distance_data(metadata)


@pytest.fixture(scope="module")
def snr_data(metadata):
    return analysis.prepare_snr_data(metadata)


def test_distance_data_is_clean(distance_data):
    assert (distance_data["sp_time_s"] > 0).all()
    assert distance_data["source_id"].notna().all()


def test_group_split_has_no_event_leakage(distance_data):
    train, test = analysis._group_train_test_split(distance_data)
    assert set(train["source_id"]).isdisjoint(set(test["source_id"]))


def test_rq3_error_table_is_ordered(distance_data):
    results = analysis.analyse_distance(distance_data)
    table = ext.analyse_error_by_distance(results)
    starts = [float(label.strip("[(").split(",")[0]) for label in table["distance_range_km"]]
    assert starts == sorted(starts)
    assert table["n_traces"].sum() == len(results["test_data"])


def test_rq4_recovers_known_velocity_factor(distance_data):
    table = ext.analyse_velocity_factor(distance_data, n_bootstrap=200)
    row = table.iloc[0]
    assert abs(row["slope_km_per_s"] - synthetic.TRUE_KM_PER_SP_SECOND) < 0.3
    assert row["slope_ci95_low"] <= row["slope_km_per_s"] <= row["slope_ci95_high"]


def test_rq5_model_beats_mean_baseline(snr_data):
    metrics = ext.analyse_magnitude_estimation(snr_data)["metrics"].set_index("model")
    assert metrics.loc["gradient_boosting", "mae_ml"] < metrics.loc["mean_baseline", "mae_ml"]
    assert metrics.loc["linear", "r_squared"] > 0.3


def test_rq6_shares_are_probabilities(snr_data):
    table = ext.analyse_detectability(snr_data)
    assert table["share_low_snr"].between(0, 1).all()
    assert table["n_traces"].sum() == len(snr_data)
