# STEAD Metadata Analysis

This student project analyzes the supplied STEAD metadata archive. It uses
pandas to read and filter data, NumPy for calculations, SciPy for fitting, and
Matplotlib for plots.

> **Important:** `data/raw/merge.csv.zip` contains metadata only. It does not
> contain waveform or HDF5 files, so this project does **not** perform FFT or
> waveform-based machine learning.

## Research questions

- **RQ1:** How well does P–S arrival time estimate source-to-station distance,
  and does source depth improve the estimate?
- **RQ2:** For local-magnitude (ML) earthquakes, is median SNR associated with
  magnitude after accounting for distance and depth?

The full method and limitations are documented in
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

## Run the analysis

```powershell
.venv\Scripts\python -m snakemake --cores 1
```

To run only the Python script:

```powershell
.venv\Scripts\python src\analysis.py --archive data\raw\merge.csv.zip
```

## Run tests

```powershell
.venv\Scripts\python -m pytest -q
```

The Snakemake workflow reads `data/raw/merge.csv.zip` and writes CSV tables to
`results/tables/` and figures to `results/figures/`.

## Dataset

The supplied archive contains 1,265,657 metadata rows. It includes
1,030,231 local-earthquake rows and 235,426 noise rows. Noise rows do not contain
the earthquake variables used by RQ1 and RQ2.

Source: [STEAD on Kaggle](https://www.kaggle.com/datasets/isevilla/stanford-earthquake-dataset-stead?resource=download).
The original dataset paper is [Mousavi et al. (2019)](https://doi.org/10.1109/ACCESS.2019.2947848).

## Main findings

- RQ1: The depth-aware model produced lower held-out error than the linear
  P–S-only model.
- RQ2: The event-level model found a positive adjusted association between ML
  magnitude and median SNR. This is descriptive, not a causal conclusion.

Regenerate the analysis before relying on numbers in the paper. Actual software
versions are saved in `results/tables/software_versions.csv`.

## Before submission

The team must still add the public repository URL, accurate team names and
contributions, and verify the LaTeX paper against the course handout.
# CSPC_FinalProject
# CSPC_FinalProject
