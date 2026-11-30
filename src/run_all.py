"""Run every analysis of the project with one command.

Real data:
    python src/run_all.py --archive data/raw/merge.csv.zip
    python src/run_all.py --archive data/raw/merge.csv.zip --hdf5 data/raw/merge.hdf5

Quick demo on synthetic data (no download, results go to results_demo/):
    python src/run_all.py --demo
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import analysis
from extended_analysis import run_extended
from synthetic import write_synthetic_archive, write_synthetic_hdf5
from waveform_fft import run_waveform_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--archive", type=Path, default=analysis.DEFAULT_ARCHIVE,
                        help="STEAD metadata CSV or ZIP")
    parser.add_argument("--hdf5", type=Path, default=None,
                        help="STEAD waveform HDF5 (enables RQ7-RQ8; skipped if omitted)")
    parser.add_argument("--waveforms-per-class", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=analysis.RANDOM_SEED)
    parser.add_argument("--demo", action="store_true", help="use small synthetic data")
    args = parser.parse_args()

    tables_dir, figures_dir = analysis.TABLES_DIR, analysis.FIGURES_DIR
    archive, hdf5, per_class = args.archive, args.hdf5, args.waveforms_per_class

    if args.demo:
        workdir = Path(tempfile.mkdtemp(prefix="stead_demo_"))
        archive = workdir / "merge.csv.zip"
        hdf5 = workdir / "merge.hdf5"
        metadata = write_synthetic_archive(archive, n_events=120, n_noise=250, seed=args.seed)
        write_synthetic_hdf5(hdf5, metadata, seed=args.seed)
        tables_dir = analysis.PROJECT_ROOT / "results_demo" / "tables"
        figures_dir = analysis.PROJECT_ROOT / "results_demo" / "figures"
        per_class = 250
        print(f"DEMO MODE: synthetic data in {workdir}; results in results_demo/")

    # RQ1-RQ2 (original analysis)
    results = analysis.run_analysis(archive, tables_dir, figures_dir, args.seed)

    # RQ3-RQ6 reuse the cleaned data from the step above
    metadata = analysis.load_metadata(archive)
    distance_data = analysis.prepare_distance_data(metadata)
    snr_data = analysis.prepare_snr_data(metadata)
    run_extended(results["distance"], distance_data, snr_data, tables_dir, figures_dir, args.seed)

    # RQ7-RQ8 need the waveform file
    if hdf5 is not None:
        csv_for_traces = archive
        run_waveform_analysis(csv_for_traces, hdf5, per_class, tables_dir, figures_dir, args.seed)
    else:
        print("\nNo --hdf5 given: skipping the waveform/FFT questions (RQ7-RQ8).")


if __name__ == "__main__":
    main()
