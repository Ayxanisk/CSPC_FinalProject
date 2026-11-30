"""FFT analysis of real STEAD waveforms (needs the HDF5 file, not just the CSV).

RQ7  How do earthquake and noise spectra differ?
RQ8  Can a classifier tell earthquakes from noise using only FFT features, and
     does spectral *shape* add anything beyond plain signal energy?

Expected files (names from the Kaggle download):
    merge.csv  (or merge.csv.zip)  - metadata with trace_name, trace_category, source_id
    merge.hdf5                     - group "data", dataset per trace_name, shape (6000, 3)

Only a balanced random sample (default 2000 traces per class) is read, so the
80+ GB file never has to fit in memory.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from analysis import FIGURES_DIR, RANDOM_SEED, SAMPLE_RATE_HZ, TABLES_DIR

BANDS_HZ = [(0.5, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 50)]
BAND_NAMES = [f"band_{low}-{high}Hz" for low, high in BANDS_HZ]
FEATURE_NAMES = ["log_total_power"] + BAND_NAMES + ["spectral_centroid_hz", "dominant_freq_hz"]
ENERGY_ONLY = ["log_total_power"]
CHUNK_SIZE = 250


def load_waveform_index(
    metadata_path: Path, per_class: int = 2_000, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Balanced random sample of earthquake / noise rows with a grouping key."""
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    columns = ["trace_name", "trace_category", "source_id"]
    frame = pd.read_csv(
        metadata_path,
        compression="zip" if metadata_path.suffix.lower() == ".zip" else "infer",
        usecols=lambda c: c in columns,
        low_memory=False,
    )
    frame["trace_category"] = frame["trace_category"].astype(str).str.strip()
    parts = []
    for category, label in [("earthquake_local", 1), ("noise", 0)]:
        subset = frame[frame["trace_category"] == category]
        if subset.empty:
            raise ValueError(f"No rows with trace_category == {category!r}")
        subset = subset.sample(n=min(per_class, len(subset)), random_state=seed).copy()
        subset["label"] = label
        parts.append(subset)
    index = pd.concat(parts, ignore_index=True)
    # Traces of one earthquake must stay on the same side of the split.
    index["group"] = np.where(
        index["label"] == 1, index["source_id"].astype(str), index["trace_name"].astype(str)
    )
    return index[["trace_name", "label", "group"]]


def spectral_features(
    waveforms: np.ndarray, sample_rate_hz: float = SAMPLE_RATE_HZ
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FFT features for an array shaped (n_traces, n_samples, n_components).

    Returns (features, frequencies, log10 amplitude spectrum averaged over components).
    """
    waveforms = np.asarray(waveforms, dtype=np.float64)
    waveforms = waveforms - waveforms.mean(axis=1, keepdims=True)
    window = np.hanning(waveforms.shape[1])[None, :, None]
    spectrum = np.abs(np.fft.rfft(waveforms * window, axis=1)) / waveforms.shape[1]
    power = (spectrum**2).mean(axis=2)  # average over the three components
    frequencies = np.fft.rfftfreq(waveforms.shape[1], d=1.0 / sample_rate_hz)

    total_power = power[:, frequencies >= 0.5].sum(axis=1) + 1e-30
    band_share = []
    for low, high in BANDS_HZ:
        in_band = (frequencies >= low) & (frequencies < high)
        band_share.append(np.log10(power[:, in_band].sum(axis=1) / total_power + 1e-12))
    usable = frequencies >= 0.5
    centroid = (power[:, usable] * frequencies[usable]).sum(axis=1) / total_power
    dominant = frequencies[usable][np.argmax(power[:, usable], axis=1)]

    features = np.column_stack([np.log10(total_power), *band_share, centroid, dominant])
    return features, frequencies, np.log10(np.sqrt(power) + 1e-15)


def extract_features(hdf5_path: Path, index: pd.DataFrame) -> dict:
    """Read the sampled traces in chunks and compute FFT features."""
    try:
        import h5py
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("h5py is required for waveform analysis: pip install h5py") from error

    hdf5_path = Path(hdf5_path)
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    feature_blocks = []
    spectrum_sum = {0: None, 1: None}
    spectrum_count = {0: 0, 1: 0}
    frequencies = None
    names = index["trace_name"].tolist()
    labels = index["label"].to_numpy()

    with h5py.File(hdf5_path, "r") as handle:
        data = handle["data"]
        for start in range(0, len(names), CHUNK_SIZE):
            chunk_names = names[start : start + CHUNK_SIZE]
            chunk = np.stack([data[name][()] for name in chunk_names]).astype(np.float32)
            features, frequencies, log_spectra = spectral_features(chunk)
            feature_blocks.append(features)
            for label in (0, 1):
                selected = log_spectra[labels[start : start + CHUNK_SIZE] == label]
                if len(selected):
                    total = selected.sum(axis=0)
                    spectrum_sum[label] = total if spectrum_sum[label] is None else spectrum_sum[label] + total
                    spectrum_count[label] += len(selected)

    mean_spectra = {
        label: spectrum_sum[label] / spectrum_count[label]
        for label in (0, 1)
        if spectrum_count[label]
    }
    return {
        "features": pd.DataFrame(np.vstack(feature_blocks), columns=FEATURE_NAMES),
        "frequencies": frequencies,
        "mean_log_spectra": mean_spectra,
    }


def classify_earthquake_vs_noise(
    features: pd.DataFrame, index: pd.DataFrame, random_seed: int = RANDOM_SEED
) -> dict:
    """Group-aware train/test split, energy-only baseline vs full FFT features."""
    labels = index["label"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_seed)
    train_idx, test_idx = next(splitter.split(features, labels, groups=index["group"]))

    models = {
        "energy_only_logistic": (
            ENERGY_ONLY,
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000)),
        ),
        "fft_random_forest": (
            FEATURE_NAMES,
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=random_seed
            ),
        ),
    }
    rows, matrices, importances = [], {}, None
    for name, (columns, model) in models.items():
        model.fit(features.iloc[train_idx][columns], labels[train_idx])
        probability = model.predict_proba(features.iloc[test_idx][columns])[:, 1]
        predicted = (probability >= 0.5).astype(int)
        truth = labels[test_idx]
        rows.append(
            {
                "model": name,
                "train_traces": len(train_idx),
                "test_traces": len(test_idx),
                "accuracy": accuracy_score(truth, predicted),
                "precision": precision_score(truth, predicted, zero_division=0),
                "recall": recall_score(truth, predicted, zero_division=0),
                "f1": f1_score(truth, predicted, zero_division=0),
                "roc_auc": roc_auc_score(truth, probability),
            }
        )
        matrices[name] = confusion_matrix(truth, predicted, labels=[0, 1])
        if name == "fft_random_forest":
            importances = pd.DataFrame(
                {"feature": columns, "importance": model.feature_importances_}
            ).sort_values("importance", ascending=False)
    return {
        "metrics": pd.DataFrame(rows),
        "confusion": matrices,
        "importance": importances,
    }


def make_waveform_figures(extracted: dict, classification: dict, output_dir: Path = FIGURES_DIR) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frequencies = extracted["frequencies"]
    keep = frequencies > 0
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for label, name in [(1, "Earthquake"), (0, "Noise")]:
        if label in extracted["mean_log_spectra"]:
            axis.plot(frequencies[keep], extracted["mean_log_spectra"][label][keep], label=name)
    axis.set_xscale("log")
    axis.set(xlabel="Frequency (Hz)", ylabel="Mean log10 amplitude", title="Average FFT spectrum")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / "rq7_mean_spectra.png", dpi=180)
    plt.close(figure)

    importance = classification["importance"].iloc[::-1]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.barh(importance["feature"], importance["importance"])
    axis.set(xlabel="Random-forest importance", title="Which FFT features separate earthquakes from noise")
    figure.tight_layout()
    figure.savefig(output_dir / "rq8_feature_importance.png", dpi=180)
    plt.close(figure)


def run_waveform_analysis(
    metadata_path: Path,
    hdf5_path: Path,
    per_class: int = 2_000,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    random_seed: int = RANDOM_SEED,
) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    index = load_waveform_index(metadata_path, per_class, random_seed)
    extracted = extract_features(hdf5_path, index)
    classification = classify_earthquake_vs_noise(extracted["features"], index, random_seed)

    summary = extracted["features"].assign(label=index["label"].to_numpy()).groupby("label").mean()
    summary.index = summary.index.map({0: "noise", 1: "earthquake"})
    summary.to_csv(tables_dir / "rq7_mean_features_by_class.csv")
    classification["metrics"].to_csv(tables_dir / "rq8_classifier_metrics.csv", index=False)
    classification["importance"].to_csv(tables_dir / "rq8_feature_importance.csv", index=False)
    make_waveform_figures(extracted, classification, figures_dir)

    fmt = lambda x: f"{x:.4f}"
    print(f"\nWaveform sample: {int((index['label'] == 1).sum())} earthquake + "
          f"{int((index['label'] == 0).sum())} noise traces")
    print("\nRQ7 mean FFT features by class")
    print(summary.to_string(float_format=fmt))
    print("\nRQ8 earthquake vs noise (held-out groups)")
    print(classification["metrics"].to_string(index=False, float_format=fmt))
    for name, matrix in classification["confusion"].items():
        print(f"\nConfusion matrix {name} (rows=true noise/eq, cols=pred noise/eq)\n{matrix}")
    print("\nFeature importance")
    print(classification["importance"].to_string(index=False, float_format=fmt))
    return {"extracted": extracted, "classification": classification, "summary": summary}
