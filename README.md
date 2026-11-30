# STEAD Metadata Analysis

This student project analyzes the supplied STEAD metadata archive. It uses
pandas to read and filter data, NumPy for calculations, SciPy for fitting, and
Matplotlib for plots.

> **Important:** `data/raw/merge.csv.zip` contains metadata only. It does not
> contain waveform or HDF5 files, so the basic analysis does **not** perform
> FFT or waveform-based machine learning.

## Research questions and current status

The project defines eight research questions:

| Question | What it answers | Status |
|---|---|---|
| RQ1 | Can S-P time estimate distance, and does depth improve the estimate? | Implemented and included in the main pipeline |
| RQ2 | Is ML magnitude associated with SNR after controlling for distance and depth? | Implemented and included in the main pipeline |
| RQ3 | How does distance-estimation error change by distance range? | Implemented for metadata |
| RQ4 | What S-P slope/velocity factor is implied, with uncertainty? | Implemented for metadata |
| RQ5 | Can ML magnitude be predicted from SNR, distance, and depth? | Implemented for metadata |
| RQ6 | Which magnitude/distance groups have low-SNR traces? | Implemented for metadata |
| RQ7 | How do earthquake and noise FFT spectra differ? | Code implemented; needs the separate HDF5 waveform file |
| RQ8 | Can FFT features distinguish earthquakes from noise? | Code implemented; needs the separate HDF5 waveform file |

At present, RQ1-RQ6 answer questions in the supplied metadata. RQ7-RQ8 are
optional waveform extensions because `merge.csv.zip` contains no waveform arrays.
The full question design is documented in
[`docs/research_questions.md`](docs/research_questions.md).

## Project structure

```text
data/                 The original ZIP archive and data notes
src/                  Python analysis functions
results/tables/       CSV output from the analysis
results/figures/      PNG plots from the analysis
docs/                 Research and course documentation
tests/                Small pytest tests using synthetic data
```

## Setup on Windows

Use Python 3.11. From the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the basic analysis

```powershell
.venv\Scripts\python src\analysis.py --archive data\raw\merge.csv.zip
```

Or run the complete workflow:

```powershell
.venv\Scripts\python -m snakemake --cores 1
```

## Run tests

```powershell
.venv\Scripts\python -m pytest -q
```

The metadata workflow writes CSV tables to `results/tables/` and PNG plots to
`results/figures/`. Relevant locations are:

- RQ1: `rq1_model_metrics.csv`, `rq1_model_parameters.csv`, and
  `rq1_distance_diagnostics.png`
- RQ2: `rq2_snr_model.csv`, `rq2_fit_metrics.csv`, and
  `rq2_snr_magnitude.png`
- RQ3: `rq3_error_by_distance.csv` and `rq3_error_by_distance.png`
- RQ4: `rq4_velocity_factor.csv`
- RQ5: `rq5_magnitude_metrics.csv` and `rq5_magnitude_prediction.png`
- RQ6: `rq6_low_snr_by_cell.csv` and `rq6_low_snr_heatmap.png`
- RQ7-RQ8: generated only after supplying an HDF5 waveform file.

## Dataset

The supplied archive contains 1,265,657 metadata rows, including
1,030,231 local-earthquake rows and 235,426 noise rows.

Source: [STEAD on Kaggle](https://www.kaggle.com/datasets/isevilla/stanford-earthquake-dataset-stead)

## Submission and repository status

The project is technically suitable as a small, complete metadata science
project. RQ1-RQ6 use pandas, NumPy, SciPy, statistics, curve fitting, bootstrap
uncertainty, and visualisation. RQ7-RQ8 add FFT and machine learning when STEAD
waveforms are available. This is not a complete submission-ready package until
the team materials below are completed:

- Confirm the team registration and 4-6 member composition with at least three
  specialties represented.
- Confirm that STEAD is on the approved dataset list or has written approval.
  Approval cannot be inferred from the project files.
- Replace all author, institution, email, repository-link, and contribution
  placeholders in `stead_research_paper.tex`.
- Include one clear 5-6 page main paper story. RQ1-RQ2 should remain the core;
  RQ3-RQ6 are supporting analyses and RQ7-RQ8 should appear only if waveforms are
  obtained and run.
- Add the exact public GitHub link to the paper and to a `.txt` file in the final
  Moodle ZIP.
- Compile the PDF and verify every result and figure is reproducible.
- Check the team, course, and AI-use details against the project handout.

## Team contributions

All members receive the same mark. Add only verified contributions and replace
this placeholder table before submission.

| Team member | Contribution |
|---|---|
| Member 1 | Add verified contribution |
| Member 2 | Add verified contribution |
| Member 3 | Add verified contribution |
| Member 4-6, if registered | Add verified contribution |

## What to submit

Before 4 December 2026, 23:59 Baku time, upload exactly one ZIP named
`cspc capstone <group-name>.zip` containing:

1. The complete Overleaf/LaTeX source.
2. The compiled paper PDF.
3. A `.txt` file containing the public GitHub repository link.
