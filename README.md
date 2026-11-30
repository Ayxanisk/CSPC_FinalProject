# STEAD Metadata Analysis

This student project analyzes the supplied STEAD metadata archive. It uses
pandas to read and filter data, NumPy for calculations, SciPy for fitting, and
Matplotlib for plots.

> **Important:** `data/raw/merge.csv.zip` contains metadata only. It does not
> contain waveform or HDF5 files, so the basic analysis does **not** perform
> FFT or waveform-based machine learning.

## Research questions

- **RQ1:** How well does P-S arrival time estimate source-to-station distance,
  and does source depth improve the estimate?
- **RQ2:** For local-magnitude (ML) earthquakes, is median SNR associated with
  magnitude after accounting for distance and depth?

The method and limitations are documented in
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

The workflow writes CSV tables to `results/tables/` and PNG plots to
`results/figures/`.

## Dataset

The supplied archive contains 1,265,657 metadata rows, including
1,030,231 local-earthquake rows and 235,426 noise rows.

Source: [STEAD on Kaggle](https://www.kaggle.com/datasets/isevilla/stanford-earthquake-dataset-stead)

## Before submission

Add the team names, accurate contributions, public repository URL, and check the
LaTeX paper against the course handout.
