"""Tiny synthetic STEAD-like data generator.

It exists so the whole pipeline (and the unit tests) can run without the
real STEAD archive. The numbers it produces are NOT real seismology results; the
relationships are put in by hand (distance ~ 8 km/s * S-P time, SNR rising with
magnitude, ...) so we can check that the code recovers them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 100.0
TRUE_KM_PER_SP_SECOND = 8.0


def make_synthetic_metadata(
    n_events: int = 300,
    n_noise: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Return a frame with the same columns the analysis scripts expect."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for event in range(n_events):
        magnitude = float(np.clip(rng.gamma(2.0, 0.55) + 0.2, 0.2, 5.8))
        depth = float(rng.gamma(3.0, 4.0))
        magnitude_type = "ml" if rng.random() < 0.85 else "md"
        for station in range(int(rng.integers(3, 9))):
            distance = float(rng.uniform(3, 250))
            sp_seconds = max(distance / TRUE_KM_PER_SP_SECOND + rng.normal(0, 0.3), 0.2)
            p_sample = int(rng.integers(500, 1500))
            s_sample = p_sample + int(round(sp_seconds * SAMPLE_RATE_HZ))
            snr_base = 45 + 7 * magnitude - 9 * np.log1p(distance) - 0.1 * depth
            snr = snr_base + rng.normal(0, 3, size=3)
            rows.append(
                {
                    "trace_name": f"ST{station}_{event}_EV",
                    "trace_category": "earthquake_local",
                    "source_id": f"ev{event}",
                    "source_magnitude": magnitude,
                    "source_magnitude_type": magnitude_type,
                    "source_distance_km": distance,
                    "source_depth_km": depth,
                    "snr_db": "[" + " ".join(f"{v:.2f}" for v in snr) + "]",
                    "p_arrival_sample": p_sample,
                    "s_arrival_sample": s_sample,
                }
            )

    for index in range(n_noise):
        rows.append(
            {
                "trace_name": f"ST0_{index}_NO",
                "trace_category": "noise",
                "source_id": np.nan,
                "source_magnitude": np.nan,
                "source_magnitude_type": np.nan,
                "source_distance_km": np.nan,
                "source_depth_km": np.nan,
                "snr_db": np.nan,
                "p_arrival_sample": np.nan,
                "s_arrival_sample": np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_synthetic_archive(path: Path, **kwargs) -> pd.DataFrame:
    """Write the metadata as a ZIP-compressed CSV (same layout as merge.csv.zip)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = make_synthetic_metadata(**kwargs)
    metadata.to_csv(path, index=False, compression="zip")
    return metadata
