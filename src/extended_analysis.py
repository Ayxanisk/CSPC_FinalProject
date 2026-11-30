"""Additional research questions (RQ3-RQ6) built on top of analysis.py.

RQ3  How does the S-P distance error change with distance?
RQ4  What effective velocity factor links S-P time to distance, and how certain is it?
RQ5  Can magnitude be estimated from SNR, distance and depth (held-out events)?
RQ6  Below which magnitude / distance does a trace become hard to use (low SNR)?

All of them use only the metadata CSV, like analysis.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from analysis import (
    FIGURES_DIR,
    RANDOM_SEED,
    TABLES_DIR,
    _group_train_test_split,
    _regression_metrics,
)

DISTANCE_BINS_KM = [0, 25, 50, 100, 150, 250, np.inf]
MAGNITUDE_BINS = [-np.inf, 1, 2, 3, 4, np.inf]
LOW_SNR_THRESHOLD_DB = 10.0
MIN_CELL_COUNT = 30
VP_VS_RATIO = 1.73  # textbook crustal value, an assumption used only for RQ4


# --------------------------------------------------------------------- RQ3
def analyse_error_by_distance(distance_results: dict) -> pd.DataFrame:
    """MAE of each RQ1 model inside distance ranges (held-out events only)."""
    test = distance_results["test_data"].copy()
    test["distance_range"] = pd.cut(test["source_distance_km"], DISTANCE_BINS_KM, right=False)
    rows = []
    # Grouping by a categorical keeps the ranges in increasing order.
    for interval, group in test.groupby("distance_range", observed=True):
        observed = group["source_distance_km"].to_numpy()
        row = {"distance_range_km": str(interval), "n_traces": len(group)}
        for name, column in [
            ("baseline", "predicted_baseline_km"),
            ("quadratic", "predicted_quadratic_km"),
            ("depth_aware", "predicted_depth_aware_km"),
        ]:
            row[f"mae_{name}_km"] = float(np.mean(np.abs(observed - group[column].to_numpy())))
        row["relative_mae_depth_aware"] = row["mae_depth_aware_km"] / float(np.mean(observed))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- RQ4
def _slope_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_mean, y_mean = x.mean(), y.mean()
    variance = np.sum((x - x_mean) ** 2)
    slope = np.sum((x - x_mean) * (y - y_mean)) / variance if variance else np.nan
    return float(slope), float(y_mean - slope * x_mean)


def analyse_velocity_factor(
    distance_data: pd.DataFrame,
    n_bootstrap: int = 1_000,
    random_seed: int = RANDOM_SEED,
    vp_vs_ratio: float = VP_VS_RATIO,
) -> pd.DataFrame:
    """Bootstrap (over earthquakes) the slope of distance vs S-P time.

    distance ~= slope * (tS - tP)  with slope = Vp / (Vp/Vs - 1), so a given
    Vp/Vs ratio turns the slope into an implied P velocity.
    """
    events = distance_data.groupby("source_id").agg(
        sp=("sp_time_s", "median"), distance=("source_distance_km", "median")
    )
    x = events["sp"].to_numpy(dtype=float)
    y = events["distance"].to_numpy(dtype=float)
    if len(events) < 3:
        raise ValueError("Need at least three events for the bootstrap")

    rng = np.random.default_rng(random_seed)
    slopes = np.empty(n_bootstrap)
    intercepts = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        pick = rng.integers(0, len(x), len(x))
        slopes[i], intercepts[i] = _slope_intercept(x[pick], y[pick])

    slope, intercept = _slope_intercept(x, y)
    low, high = np.nanpercentile(slopes, [2.5, 97.5])
    return pd.DataFrame(
        [
            {
                "events": len(events),
                "slope_km_per_s": slope,
                "slope_ci95_low": low,
                "slope_ci95_high": high,
                "intercept_km": intercept,
                "assumed_vp_vs": vp_vs_ratio,
                "implied_vp_km_per_s": slope * (vp_vs_ratio - 1.0),
                "implied_vp_ci95_low": low * (vp_vs_ratio - 1.0),
                "implied_vp_ci95_high": high * (vp_vs_ratio - 1.0),
                "bootstrap_draws": n_bootstrap,
            }
        ]
    )


# --------------------------------------------------------------------- RQ5
def analyse_magnitude_estimation(
    snr_data: pd.DataFrame, random_seed: int = RANDOM_SEED
) -> dict:
    """Predict ML from SNR, log-distance and depth on held-out earthquakes."""
    train, test = _group_train_test_split(snr_data, random_seed=random_seed)

    def features(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                frame["snr_trace_median_db"].to_numpy(dtype=float),
                np.log1p(frame["source_distance_km"].to_numpy(dtype=float)),
                frame["source_depth_km"].to_numpy(dtype=float),
            ]
        )

    x_train, x_test = features(train), features(test)
    y_train = train["source_magnitude"].to_numpy(dtype=float)
    y_test = test["source_magnitude"].to_numpy(dtype=float)

    predictions = {"mean_baseline": np.full_like(y_test, y_train.mean())}

    design_train = np.column_stack([np.ones(len(x_train)), x_train])
    coefficients, *_ = np.linalg.lstsq(design_train, y_train, rcond=None)
    predictions["linear"] = np.column_stack([np.ones(len(x_test)), x_test]) @ coefficients

    boosted = HistGradientBoostingRegressor(random_state=random_seed)
    boosted.fit(x_train, y_train)
    predictions["gradient_boosting"] = boosted.predict(x_test)

    rows = []
    for name, predicted in predictions.items():
        metrics = _regression_metrics(y_test, predicted)
        rows.append(
            {
                "model": name,
                "train_rows": len(train),
                "test_rows": len(test),
                "test_events": test["source_id"].nunique(),
                "mae_ml": metrics["mae"],
                "rmse_ml": metrics["rmse"],
                "r_squared": metrics["r_squared"],
            }
        )
    test_out = test.copy()
    test_out["predicted_magnitude"] = predictions["gradient_boosting"]
    return {
        "metrics": pd.DataFrame(rows),
        "test_data": test_out,
        "linear_coefficients": dict(
            zip(["intercept", "snr_db", "log1p_distance", "depth_km"], coefficients)
        ),
    }


# --------------------------------------------------------------------- RQ6
def analyse_detectability(
    snr_data: pd.DataFrame, threshold_db: float = LOW_SNR_THRESHOLD_DB
) -> pd.DataFrame:
    """Share of traces below `threshold_db` for each magnitude x distance cell."""
    frame = snr_data.copy()
    frame["magnitude_range"] = pd.cut(frame["source_magnitude"], MAGNITUDE_BINS, right=False)
    frame["distance_range_km"] = pd.cut(
        frame["source_distance_km"], DISTANCE_BINS_KM, right=False
    )
    frame["low_snr"] = frame["snr_trace_median_db"] < threshold_db
    table = (
        frame.groupby(["magnitude_range", "distance_range_km"], observed=True)
        .agg(n_traces=("low_snr", "size"), share_low_snr=("low_snr", "mean"))
        .reset_index()
    )
    table["magnitude_range"] = table["magnitude_range"].astype(str)
    table["distance_range_km"] = table["distance_range_km"].astype(str)
    table["threshold_db"] = threshold_db
    return table


# ------------------------------------------------------------------ figures
def make_extended_figures(
    error_table: pd.DataFrame,
    magnitude_results: dict,
    detect_table: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # RQ3
    figure, axis = plt.subplots(figsize=(7, 4.5))
    positions = np.arange(len(error_table))
    width = 0.27
    for offset, (label, column) in enumerate(
        [("S-P only", "mae_baseline_km"), ("Quadratic", "mae_quadratic_km"), ("S-P + depth", "mae_depth_aware_km")]
    ):
        axis.bar(positions + (offset - 1) * width, error_table[column], width, label=label)
    axis.set_xticks(positions, error_table["distance_range_km"], rotation=20)
    axis.set(xlabel="Observed distance range (km)", ylabel="MAE (km)", title="Distance error by range")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / "rq3_error_by_distance.png", dpi=180)
    plt.close(figure)

    # RQ5
    test = magnitude_results["test_data"]
    sample = test.sample(n=min(8_000, len(test)), random_state=RANDOM_SEED)
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.scatter(sample["source_magnitude"], sample["predicted_magnitude"], s=8, alpha=0.25)
    low = float(min(sample["source_magnitude"].min(), sample["predicted_magnitude"].min()))
    high = float(max(sample["source_magnitude"].max(), sample["predicted_magnitude"].max()))
    axis.plot([low, high], [low, high], "k--", linewidth=1)
    axis.set(xlabel="Catalog ML", ylabel="Predicted ML", title="Magnitude from SNR (held-out events)")
    figure.tight_layout()
    figure.savefig(output_dir / "rq5_magnitude_prediction.png", dpi=180)
    plt.close(figure)

    # RQ6 heat-map (cells with few traces are blanked out)
    shares = detect_table.pivot(
        index="magnitude_range", columns="distance_range_km", values="share_low_snr"
    )
    counts = detect_table.pivot(
        index="magnitude_range", columns="distance_range_km", values="n_traces"
    )
    shares = shares.where(counts >= MIN_CELL_COUNT)
    shares = shares.reindex(
        index=[str(i) for i in pd.IntervalIndex.from_breaks(MAGNITUDE_BINS, closed="left")],
        columns=[str(i) for i in pd.IntervalIndex.from_breaks(DISTANCE_BINS_KM, closed="left")],
    )
    figure, axis = plt.subplots(figsize=(8, 4.5))
    image = axis.imshow(shares.to_numpy(dtype=float), vmin=0, vmax=1, cmap="viridis_r", aspect="auto")
    axis.set_xticks(range(shares.shape[1]), shares.columns, rotation=25)
    axis.set_yticks(range(shares.shape[0]), shares.index)
    axis.set(xlabel="Distance range (km)", ylabel="Magnitude range (ML)",
             title=f"Share of traces with SNR < {LOW_SNR_THRESHOLD_DB:.0f} dB")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "rq6_low_snr_heatmap.png", dpi=180)
    plt.close(figure)


def run_extended(
    distance_results: dict,
    distance_data: pd.DataFrame,
    snr_data: pd.DataFrame,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """Run RQ3-RQ6, write tables/figures, print a short report."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    error_table = analyse_error_by_distance(distance_results)
    velocity_table = analyse_velocity_factor(distance_data, random_seed=random_seed)
    magnitude_results = analyse_magnitude_estimation(snr_data, random_seed=random_seed)
    detect_table = analyse_detectability(snr_data)

    error_table.to_csv(tables_dir / "rq3_error_by_distance.csv", index=False)
    velocity_table.to_csv(tables_dir / "rq4_velocity_factor.csv", index=False)
    magnitude_results["metrics"].to_csv(tables_dir / "rq5_magnitude_metrics.csv", index=False)
    detect_table.to_csv(tables_dir / "rq6_low_snr_by_cell.csv", index=False)
    make_extended_figures(error_table, magnitude_results, detect_table, figures_dir)

    fmt = lambda x: f"{x:.4f}"
    print("\nRQ3 distance error by range (held-out events)")
    print(error_table.to_string(index=False, float_format=fmt))
    print("\nRQ4 velocity factor (bootstrap over events)")
    print(velocity_table.T.to_string(header=False, float_format=fmt))
    print("\nRQ5 magnitude estimation from SNR (held-out events)")
    print(magnitude_results["metrics"].to_string(index=False, float_format=fmt))
    print("\nRQ6 low-SNR share per magnitude x distance cell")
    print(detect_table.to_string(index=False, float_format=fmt))
    return {
        "error_by_distance": error_table,
        "velocity": velocity_table,
        "magnitude": magnitude_results,
        "detectability": detect_table,
    }
