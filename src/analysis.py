"""Simple analysis of the STEAD metadata used for the project.

This file uses basic pandas, NumPy, SciPy, and Matplotlib ideas:
- pandas loads and filters tables
- NumPy makes arrays and calculates errors
- SciPy fits simple equations
- Matplotlib makes plots

The data contains metadata only. It does not contain earthquake waveforms.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
from pathlib import Path

# Set a project folder for Matplotlib so the library can save its cache.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.optimize import curve_fit


DATA_FILE = PROJECT_ROOT / "data" / "raw" / "merge.csv.zip"
TABLE_FOLDER = PROJECT_ROOT / "results" / "tables"
FIGURE_FOLDER = PROJECT_ROOT / "results" / "figures"

SAMPLE_RATE = 100
RANDOM_SEED = 20261121
TEST_FRACTION = 0.20
PLOT_ROW_LIMIT = 8000

# Short names above are used by the beginner-friendly scripts. These aliases
# keep the older project runner and tests working.
DEFAULT_ARCHIVE = DATA_FILE
TABLES_DIR = TABLE_FOLDER
FIGURES_DIR = FIGURE_FOLDER
SAMPLE_RATE_HZ = SAMPLE_RATE

NEEDED_COLUMNS = [
    "trace_category",
    "source_id",
    "source_magnitude",
    "source_magnitude_type",
    "source_distance_km",
    "source_depth_km",
    "snr_db",
    "p_arrival_sample",
    "s_arrival_sample",
]


def load_metadata(file_path: Path = DATA_FILE) -> pd.DataFrame:
    """Load the STEAD CSV from a ZIP file."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("Could not find the data archive: " + str(file_path))

    data = pd.read_csv(
        file_path,
        compression="zip" if file_path.suffix.lower() == ".zip" else "infer",
        usecols=lambda name: name in NEEDED_COLUMNS,
        low_memory=False,
    )

    for column in NEEDED_COLUMNS:
        if column not in data.columns:
            raise ValueError("The archive is missing this column: " + column)

    data["source_id"] = data["source_id"].astype("string").str.strip()
    data["trace_category"] = data["trace_category"].astype("string").str.strip()
    data["source_magnitude_type"] = (
        data["source_magnitude_type"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    return data


def make_numbers(data: pd.DataFrame, column_names: list[str]) -> pd.DataFrame:
    """Copy a table and change selected columns into numbers."""
    result = data.copy()

    for name in column_names:
        result[name] = pd.to_numeric(result[name], errors="coerce")

    return result


def prepare_distance_data(data: pd.DataFrame) -> pd.DataFrame:
    """Keep earthquake rows that have the values needed for RQ1."""
    number_columns = [
        "source_distance_km",
        "source_depth_km",
        "p_arrival_sample",
        "s_arrival_sample",
    ]
    data = make_numbers(data, number_columns)

    is_earthquake = data["trace_category"] == "earthquake_local"
    has_event_id = data["source_id"].notna() & (data["source_id"] != "")
    distance_is_valid = data["source_distance_km"] >= 0
    p_pick_is_valid = data["p_arrival_sample"] >= 0
    s_pick_is_valid = data["s_arrival_sample"] > data["p_arrival_sample"]

    number_values = data[number_columns].to_numpy()
    numbers_are_finite = np.isfinite(number_values).all(axis=1)

    keep_rows = (
        is_earthquake
        & has_event_id
        & distance_is_valid
        & p_pick_is_valid
        & s_pick_is_valid
        & numbers_are_finite
    )

    result = data.loc[
        keep_rows,
        [
            "source_id",
            "source_distance_km",
            "source_depth_km",
            "p_arrival_sample",
            "s_arrival_sample",
        ],
    ].copy()

    # The difference is in samples. Divide by 100 to get seconds.
    result["sp_time_s"] = (
        result["s_arrival_sample"] - result["p_arrival_sample"]
    ) / SAMPLE_RATE

    return result.reset_index(drop=True)


def linear_model(sp_time_s, intercept, slope):
    """Straight-line model: distance = intercept + slope * S-P time."""
    return intercept + slope * sp_time_s


def quadratic_model(sp_time_s, intercept, first_slope, second_slope):
    """Quadratic model: distance = intercept + b1*x + b2*x^2."""
    return intercept + first_slope * sp_time_s + second_slope * sp_time_s**2


def depth_model(inputs, intercept, sp_slope, depth_slope):
    """Model using both S-P time and source depth."""
    sp_time_s, depth_km = inputs
    return intercept + sp_slope * sp_time_s + depth_slope * depth_km


def calculate_errors(actual, predicted) -> dict:
    """Calculate MAE, RMSE, and R-squared for a model."""
    residual = actual - predicted

    squared_error = residual**2
    mae = np.mean(np.abs(residual))
    rmse = np.sqrt(np.mean(squared_error))

    total_variation = np.sum((actual - np.mean(actual))**2)
    if total_variation == 0:
        r_squared = np.nan
    else:
        r_squared = 1 - np.sum(squared_error) / total_variation

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r_squared": float(r_squared),
    }


def split_by_event(data: pd.DataFrame, test_fraction=TEST_FRACTION,
                  random_seed=RANDOM_SEED):
    """Split events into training and test sets. Traces stay with their event."""
    if test_fraction <= 0 or test_fraction >= 1:
        raise ValueError("test_fraction must be between 0 and 1")

    event_ids = data["source_id"].drop_duplicates().to_numpy()
    if len(event_ids) < 2:
        raise ValueError("At least two event IDs are needed")

    random = np.random.default_rng(random_seed)
    random_ids = random.permutation(event_ids)

    test_count = int(round(len(random_ids) * test_fraction))
    test_count = max(1, test_count)
    test_count = min(test_count, len(random_ids) - 1)

    test_ids = random_ids[:test_count]
    test_rows = data["source_id"].isin(test_ids)

    train = data.loc[~test_rows].copy()
    test = data.loc[test_rows].copy()
    return train, test


# Compatibility names used by the older runner and tests.
_group_train_test_split = split_by_event
_regression_metrics = calculate_errors


def analyze_distance(data: pd.DataFrame,
                     test_fraction: float = TEST_FRACTION,
                     random_seed: int = RANDOM_SEED) -> dict:
    """Fit and compare the three RQ1 models."""
    train, test = split_by_event(data, test_fraction, random_seed)

    train_time = train["sp_time_s"].to_numpy()
    train_depth = train["source_depth_km"].to_numpy()
    train_distance = train["source_distance_km"].to_numpy()

    test_time = test["sp_time_s"].to_numpy()
    test_depth = test["source_depth_km"].to_numpy()
    test_distance = test["source_distance_km"].to_numpy()

    # Fit each equation to the training events.
    linear_numbers, _ = curve_fit(
        linear_model,
        train_time,
        train_distance,
        p0=[0, 10],
    )

    quadratic_numbers, _ = curve_fit(
        quadratic_model,
        train_time,
        train_distance,
        p0=[linear_numbers[0], linear_numbers[1], 0],
    )

    depth_numbers, _ = curve_fit(
        depth_model,
        (train_time, train_depth),
        train_distance,
        p0=[linear_numbers[0], linear_numbers[1], 0],
    )

    test = test.copy()
    test["linear_prediction"] = linear_model(test_time, *linear_numbers)
    test["quadratic_prediction"] = quadratic_model(test_time, *quadratic_numbers)
    test["depth_prediction"] = depth_model(
        (test_time, test_depth),
        *depth_numbers,
    )

    # Names used by the expanded RQ3-RQ6 scripts.
    test["predicted_baseline_km"] = test["linear_prediction"]
    test["predicted_quadratic_km"] = test["quadratic_prediction"]
    test["predicted_depth_aware_km"] = test["depth_prediction"]

    metric_rows = []
    model_list = [
        ("linear_s_p_only", "linear_prediction"),
        ("quadratic_s_p_only", "quadratic_prediction"),
        ("linear_s_p_and_depth", "depth_prediction"),
    ]

    for model_name, prediction_column in model_list:
        predicted = test[prediction_column].to_numpy()
        errors = calculate_errors(test_distance, predicted)

        metric_rows.append({
            "model": model_name,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_events": train["source_id"].nunique(),
            "test_events": test["source_id"].nunique(),
            "mae_km": errors["mae"],
            "rmse_km": errors["rmse"],
            "r_squared": errors["r_squared"],
        })

    parameter_rows = [
        {
            "model": "linear_s_p_only",
            "intercept": linear_numbers[0],
            "sp_slope": linear_numbers[1],
            "quadratic_sp_slope": np.nan,
            "depth_slope": np.nan,
        },
        {
            "model": "quadratic_s_p_only",
            "intercept": quadratic_numbers[0],
            "sp_slope": quadratic_numbers[1],
            "quadratic_sp_slope": quadratic_numbers[2],
            "depth_slope": np.nan,
        },
        {
            "model": "linear_s_p_and_depth",
            "intercept": depth_numbers[0],
            "sp_slope": depth_numbers[1],
            "quadratic_sp_slope": np.nan,
            "depth_slope": depth_numbers[2],
        },
    ]

    return {
        "metrics": pd.DataFrame(metric_rows),
        "parameters": pd.DataFrame(parameter_rows),
        "test_data": test,
    }


analyse_distance = analyze_distance


def median_snr(text):
    """Read a three-component SNR value and return its median."""
    if pd.isna(text):
        return np.nan

    text = str(text).strip()
    if text == "":
        return np.nan

    number_strings = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if len(number_strings) == 0:
        return np.nan

    numbers = np.array(number_strings, dtype=float)
    return float(np.median(numbers))


_median_component_snr = median_snr


def prepare_snr_data(data: pd.DataFrame) -> pd.DataFrame:
    """Keep ML-earthquake traces that have complete RQ2 values."""
    data = make_numbers(
        data,
        ["source_magnitude", "source_distance_km", "source_depth_km"],
    )

    data["snr_median_db"] = data["snr_db"].apply(median_snr)

    has_event_id = data["source_id"].notna() & (data["source_id"] != "")
    is_ml_earthquake = (
        (data["trace_category"] == "earthquake_local")
        & (data["source_magnitude_type"] == "ml")
    )

    number_columns = [
        "source_magnitude",
        "source_distance_km",
        "source_depth_km",
        "snr_median_db",
    ]
    number_values = data[number_columns].to_numpy()
    numbers_are_finite = np.isfinite(number_values).all(axis=1)

    keep_rows = (
        is_ml_earthquake
        & has_event_id
        & numbers_are_finite
        & (data["source_distance_km"] >= 0)
    )

    result = data.loc[
        keep_rows,
        [
            "source_id",
            "source_magnitude",
            "source_distance_km",
            "source_depth_km",
            "snr_median_db",
        ],
    ].copy()
    # Older project modules use this descriptive name.
    result["snr_trace_median_db"] = result["snr_median_db"]
    return result.reset_index(drop=True)


def snr_model(inputs, intercept, magnitude_slope,
              distance_slope, depth_slope):
    """Fit SNR with magnitude, log distance, and depth."""
    magnitude, log_distance, depth = inputs
    return (
        intercept
        + magnitude_slope * magnitude
        + distance_slope * log_distance
        + depth_slope * depth
    )


def analyze_snr(data: pd.DataFrame) -> dict:
    """Create one row per event and fit the RQ2 model."""
    if data.empty:
        raise ValueError("No valid ML-earthquake rows were found")

    events = data.groupby("source_id", as_index=False).agg(
        source_magnitude=("source_magnitude", "median"),
        source_distance_km=("source_distance_km", "median"),
        source_depth_km=("source_depth_km", "median"),
        snr_median_db=("snr_median_db", "median"),
        trace_count=("snr_median_db", "size"),
    )

    events["log_distance"] = np.log1p(events["source_distance_km"])

    inputs = (
        events["source_magnitude"].to_numpy(),
        events["log_distance"].to_numpy(),
        events["source_depth_km"].to_numpy(),
    )
    actual_snr = events["snr_median_db"].to_numpy()

    initial_values = [float(np.median(actual_snr)), 0, 0, 0]
    numbers, covariance = curve_fit(
        snr_model,
        inputs,
        actual_snr,
        p0=initial_values,
    )

    events["predicted_snr_db"] = snr_model(inputs, *numbers)
    fit_errors = calculate_errors(actual_snr, events["predicted_snr_db"].to_numpy())

    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    degrees_of_freedom = max(len(events) - len(numbers), 1)

    t_values = numbers / standard_errors
    p_values = 2 * stats.t.sf(np.abs(t_values), df=degrees_of_freedom)
    critical_t = stats.t.ppf(0.975, df=degrees_of_freedom)

    parameter_names = [
        "intercept",
        "magnitude_per_ml",
        "log1p_distance",
        "depth_km",
    ]

    model_rows = []
    for index, name in enumerate(parameter_names):
        p_value = p_values[index]
        if p_value < 0.001:
            p_text = "<0.001"
        else:
            p_text = f"{p_value:.3e}"

        model_rows.append({
            "parameter": name,
            "estimate": numbers[index],
            "standard_error": standard_errors[index],
            "t_statistic": t_values[index],
            "ci95_low": numbers[index] - critical_t * standard_errors[index],
            "ci95_high": numbers[index] + critical_t * standard_errors[index],
            "p_value": p_text,
            "events": len(events),
        })

    fit_table = pd.DataFrame([{
        "sample": "event_level_in_sample_fit",
        "events": len(events),
        "mae_db": fit_errors["mae"],
        "rmse_db": fit_errors["rmse"],
        "r_squared": fit_errors["r_squared"],
    }])

    return {
        "events": events,
        "model_table": pd.DataFrame(model_rows),
        "fit_metrics": fit_table,
    }


analyse_snr = analyze_snr


def make_plots(distance_result: dict, snr_result: dict,
               figure_folder: Path = FIGURE_FOLDER) -> None:
    """Make and save one plot for RQ1 and one plot for RQ2."""
    figure_folder = Path(figure_folder)
    figure_folder.mkdir(parents=True, exist_ok=True)

    test = distance_result["test_data"]
    plot_rows = test.head(PLOT_ROW_LIMIT)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

    left.scatter(
        plot_rows["source_distance_km"],
        plot_rows["quadratic_prediction"],
        s=8,
        alpha=0.22,
        label="Quadratic S-P",
    )
    left.scatter(
        plot_rows["source_distance_km"],
        plot_rows["linear_prediction"],
        s=8,
        alpha=0.22,
        label="S-P only",
    )
    left.scatter(
        plot_rows["source_distance_km"],
        plot_rows["depth_prediction"],
        s=8,
        alpha=0.22,
        label="S-P and depth",
    )

    maximum = max(
        plot_rows["source_distance_km"].max(),
        plot_rows[[
            "linear_prediction",
            "quadratic_prediction",
            "depth_prediction",
        ]].max().max(),
    )
    left.plot([0, maximum], [0, maximum], color="black", linestyle="--")
    left.set_xlabel("Observed distance (km)")
    left.set_ylabel("Predicted distance (km)")
    left.set_title("Held-out predictions")
    left.legend(frameon=False)

    residual = plot_rows["source_distance_km"] - plot_rows["depth_prediction"]
    right.scatter(plot_rows["source_distance_km"], residual, s=8, alpha=0.25)
    right.axhline(0, color="black", linestyle="--")
    right.set_xlabel("Observed distance (km)")
    right.set_ylabel("Residual (km)")
    right.set_title("Depth-aware model residuals")

    fig.tight_layout()
    fig.savefig(figure_folder / "rq1_distance_diagnostics.png", dpi=180)
    plt.close(fig)

    events = snr_result["events"]
    plot_events = events.head(PLOT_ROW_LIMIT)

    magnitude_values = np.linspace(
        events["source_magnitude"].min(),
        events["source_magnitude"].max(),
        200,
    )
    median_log_distance = events["log_distance"].median()
    median_depth = events["source_depth_km"].median()

    model_numbers = snr_result["model_numbers"]
    fitted_snr = snr_model(
        (
            magnitude_values,
            np.full(200, median_log_distance),
            np.full(200, median_depth),
        ),
        *model_numbers,
    )

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        plot_events["source_magnitude"],
        plot_events["snr_median_db"],
        s=10,
        alpha=0.25,
        label="Earthquake events",
    )
    axis.plot(
        magnitude_values,
        fitted_snr,
        color="darkred",
        linewidth=2,
        label="Adjusted fit",
    )
    axis.set_xlabel("Local magnitude (ML)")
    axis.set_ylabel("Median SNR (dB)")
    axis.set_title("SNR and magnitude")
    axis.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(figure_folder / "rq2_snr_magnitude.png", dpi=180)
    plt.close(fig)


def make_summary(data: pd.DataFrame, distance_data: pd.DataFrame,
                 snr_data: pd.DataFrame, snr_result: dict) -> pd.DataFrame:
    """Make a small table of sample sizes."""
    category_counts = data["trace_category"].value_counts()

    rows = [
        {"quantity": "all_metadata_rows", "count": len(data)},
        {"quantity": "earthquake_local_rows",
         "count": int(category_counts.get("earthquake_local", 0))},
        {"quantity": "noise_rows",
         "count": int(category_counts.get("noise", 0))},
        {"quantity": "RQ1_valid_trace_rows", "count": len(distance_data)},
        {"quantity": "RQ1_unique_events",
         "count": distance_data["source_id"].nunique()},
        {"quantity": "RQ2_valid_ml_trace_rows", "count": len(snr_data)},
        {"quantity": "RQ2_unique_events",
         "count": len(snr_result["events"])},
    ]

    return pd.DataFrame(rows)


def run_analysis(file_path: Path = DATA_FILE,
                 tables_dir: Path = TABLE_FOLDER,
                 figures_dir: Path = FIGURE_FOLDER,
                 random_seed: int = RANDOM_SEED) -> dict:
    """Run the complete analysis and write tables and plots."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = load_metadata(file_path)
    distance_data = prepare_distance_data(data)
    snr_data = prepare_snr_data(data)

    if distance_data.empty:
        raise ValueError("No valid rows were found for RQ1")

    distance_result = analyze_distance(distance_data, random_seed=random_seed)
    snr_result = analyze_snr(snr_data)

    # Save the RQ2 numbers for plotting after the fit.
    snr_result["model_numbers"] = snr_result["model_table"]["estimate"].to_numpy()

    summary = make_summary(data, distance_data, snr_data, snr_result)
    summary.to_csv(tables_dir / "dataset_summary.csv", index=False)
    distance_result["metrics"].to_csv(
        tables_dir / "rq1_model_metrics.csv", index=False
    )
    distance_result["parameters"].to_csv(
        tables_dir / "rq1_model_parameters.csv", index=False
    )
    snr_result["model_table"].to_csv(
        tables_dir / "rq2_snr_model.csv", index=False
    )
    snr_result["fit_metrics"].to_csv(
        tables_dir / "rq2_fit_metrics.csv", index=False
    )

    software = pd.DataFrame([
        {"package": "python", "version": platform.python_version()},
        {"package": "numpy", "version": np.__version__},
        {"package": "scipy", "version": scipy.__version__},
        {"package": "pandas", "version": pd.__version__},
        {"package": "matplotlib", "version": matplotlib.__version__},
    ])
    software.to_csv(tables_dir / "software_versions.csv", index=False)

    make_plots(distance_result, snr_result, figures_dir)

    print("\nDataset sample sizes")
    print(summary.to_string(index=False))

    print("\nRQ1 results")
    print(distance_result["metrics"].to_string(index=False))

    print("\nRQ2 results")
    print(snr_result["model_table"].to_string(index=False))

    print("\nRQ2 fit")
    print(snr_result["fit_metrics"].to_string(index=False))

    print("\nSoftware versions")
    print(software.to_string(index=False))

    return {
        "summary": summary,
        "distance": distance_result,
        "snr": snr_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=DATA_FILE,
        help="Path to merge.csv.zip",
    )
    args = parser.parse_args()
    run_analysis(args.archive)


if __name__ == "__main__":
    main()
