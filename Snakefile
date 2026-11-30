import sys

PYTHON = sys.executable


rule all:
    input:
        "results/tables/dataset_summary.csv",
        "results/tables/rq1_model_metrics.csv",
        "results/tables/rq1_model_parameters.csv",
        "results/tables/rq2_snr_model.csv",
        "results/tables/rq2_fit_metrics.csv",
        "results/tables/rq3_error_by_distance.csv",
        "results/tables/rq4_velocity_factor.csv",
        "results/tables/rq5_magnitude_metrics.csv",
        "results/tables/rq6_low_snr_by_cell.csv",
        "results/tables/software_versions.csv",
        "results/figures/rq1_distance_diagnostics.png",
        "results/figures/rq2_snr_magnitude.png",
        "results/figures/rq3_error_by_distance.png",
        "results/figures/rq5_magnitude_prediction.png",
        "results/figures/rq6_low_snr_heatmap.png",


rule analyze_stead_metadata:
    input:
        archive="data/raw/merge.csv.zip",
        runner="src/run_all.py",
    output:
        "results/tables/dataset_summary.csv",
        "results/tables/rq1_model_metrics.csv",
        "results/tables/rq1_model_parameters.csv",
        "results/tables/rq2_snr_model.csv",
        "results/tables/rq2_fit_metrics.csv",
        "results/tables/rq3_error_by_distance.csv",
        "results/tables/rq4_velocity_factor.csv",
        "results/tables/rq5_magnitude_metrics.csv",
        "results/tables/rq6_low_snr_by_cell.csv",
        "results/tables/software_versions.csv",
        "results/figures/rq1_distance_diagnostics.png",
        "results/figures/rq2_snr_magnitude.png",
        "results/figures/rq3_error_by_distance.png",
        "results/figures/rq5_magnitude_prediction.png",
        "results/figures/rq6_low_snr_heatmap.png",
    shell:
        "{PYTHON} {input.runner} --archive {input.archive}"
