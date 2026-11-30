import numpy as np
import pytest

import analysis
import extended_analysis as ext
import synthetic
import waveform_fft as wf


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


def test_fft_finds_the_right_frequency():
    t = np.arange(6000) / 100.0
    wave = np.sin(2 * np.pi * 5.0 * t)[None, :, None].repeat(3, axis=2)
    features, freqs, _ = wf.spectral_features(wave)
    dominant = features[0, wf.FEATURE_NAMES.index("dominant_freq_hz")]
    assert abs(dominant - 5.0) < 0.1


def test_waveform_classifier_on_synthetic_hdf5(tmp_path):
    metadata = synthetic.make_synthetic_metadata(n_events=40, n_noise=120, seed=2)
    csv_path = tmp_path / "merge.csv.zip"
    metadata.to_csv(csv_path, index=False, compression="zip")
    h5_path = tmp_path / "merge.hdf5"
    synthetic.write_synthetic_hdf5(h5_path, metadata, seed=2)

    index = wf.load_waveform_index(csv_path, per_class=100, seed=3)
    extracted = wf.extract_features(h5_path, index)
    result = wf.classify_earthquake_vs_noise(extracted["features"], index, random_seed=3)
    auc = result["metrics"].set_index("model").loc["fft_random_forest", "roc_auc"]
    assert auc > 0.8
