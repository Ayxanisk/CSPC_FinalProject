# Analysis code

[`analysis.py`](analysis.py) is organized into small steps:

1. `load_metadata()` reads the ZIP and keeps the required columns.
2. `prepare_distance_data()` and `prepare_snr_data()` remove missing or invalid rows.
3. `analyse_distance()` compares the RQ1 models.
4. `analyse_snr()` aggregates traces by event and fits the RQ2 model.
5. `make_figures()` creates the PNG plots.
6. `run_analysis()` runs everything and saves the CSV tables.

The functions use pandas for tables, NumPy for arrays and calculations, SciPy
for model fitting and confidence intervals, and Matplotlib for plots. Comments
and function names are kept intentionally simple so a beginner can follow the
analysis from start to finish.
