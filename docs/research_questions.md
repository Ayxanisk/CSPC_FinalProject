# Proposed Research Questions

## Working title

**What Can STEAD Tell Us About Earthquake Distance, Signal Quality, and Signal Spectra?**

## Why this scope fits the supplied data

The supplied `merge.csv.zip` contains one CSV with metadata for 1,265,657 traces.
It does not contain `merge.hdf5` or another waveform file. In STEAD, the actual
three-component waveform arrays are stored separately in HDF5. Therefore the core
project (RQ1-RQ6) uses metadata-based statistics and curve fitting. The waveform
questions (RQ7-RQ8) are an optional extension that runs only when the team
obtains `merge.hdf5` or waveform chunks. FFT and waveform-based ML cannot be
performed from the CSV alone.

The archive contains 1,030,231 `earthquake_local` traces and 235,426 `noise`
traces. Noise records have no event magnitudes, source distances, phase picks,
or SNR values, so comparisons involving those variables must use earthquake
traces only. Magnitudes use multiple scales; restricting the magnitude analysis
to `source_magnitude_type == "ml"` avoids mixing unlike scales and leaves
724,824 records in the initial data snapshot.

## Overview of the questions

| # | Question (short) | Data needed | Status |
|---|------------------|-------------|--------|
| RQ1 | Distance from S-P time; does depth help? | CSV | Main |
| RQ2 | SNR vs magnitude, adjusted for distance and depth | CSV | Secondary |
| RQ3 | Where is the S-P distance estimate best/worst? | CSV | Extension |
| RQ4 | Velocity factor linking S-P time to distance | CSV | Extension |
| RQ5 | Magnitude estimation from SNR, distance, depth | CSV | Extension |
| RQ6 | Low-SNR region in magnitude x distance space | CSV | Extension |
| RQ7 | Earthquake vs noise spectra (FFT) | CSV + HDF5 | Optional extension |
| RQ8 | Earthquake vs noise classifier on FFT features | CSV + HDF5 | Optional extension |

## Main question

**RQ1. How accurately can the P-S arrival-time difference estimate
source-to-station distance, and does including source depth improve the
estimate?**

- **Variables:** `source_distance_km`, `p_arrival_sample`, `s_arrival_sample`,
  and `source_depth_km` for `earthquake_local` traces with finite values.
- **Derived variable:** `S-P time = (s_arrival_sample - p_arrival_sample) / 100`
  seconds. The 100 Hz sampling rate follows the STEAD dataset description.
- **Models:** compare a linear distance-versus-S-P fit, a quadratic S-P fit,
  and a linear model that also includes source depth.
- **Evaluation:** split by `source_id`, so traces of one earthquake do not occur
  in both training and test sets. Report held-out MAE, RMSE, and R² for all
  models, and inspect errors across distance and depth ranges.
- **Hypothesis:** S-P time increases with distance; depth may explain some of
  the remaining error.
- **Course tools:** use pandas for loading/filtering metadata, NumPy for the
  derived S-P variable and error metrics, SciPy for fitting/comparing models,
  and Matplotlib for the fit and residual plots.

## Secondary question

**RQ2. For local-magnitude (ML) earthquakes, is SNR associated with magnitude
after accounting for source distance and depth?**

- **Subset:** `trace_category == "earthquake_local"` and
  `source_magnitude_type == "ml"`, with valid SNR, magnitude, distance, and
  depth values.
- **SNR handling:** `snr_db` is stored as three component values; define one
  summary per trace (the median of the three components is a robust starting
  choice) and state this definition in the method.
- **Analysis:** plot SNR against magnitude and distance, then fit a regression
  that includes magnitude, log-transformed distance, and depth. Aggregate traces
  by `source_id` so each earthquake contributes one event-level observation.
  Report the magnitude coefficient and its model-based 95% confidence interval.
- **Hypothesis:** at comparable distances and depths, larger-magnitude events
  tend to have higher SNR.
- **Course tools:** use pandas/NumPy to parse the three component values and
  calculate the trace summary, SciPy for correlations and regression, and
  Matplotlib for the magnitude/SNR and residual plots.

## Extension questions (metadata only)

These reuse the cleaned data and the `source_id` split from RQ1 and RQ2, so they
need no extra files.

**RQ3. At which source distances is the S-P distance estimate most and least
accurate?**

- **Variables:** held-out predictions from the three RQ1 models and
  `source_distance_km`.
- **Analysis:** compute MAE per distance range (0-25, 25-50, 50-100, 100-150,
  150-250 km, and beyond) and the relative error for the depth-aware model;
  plot MAE by range for all three models.
- **Hypothesis:** absolute error grows with distance, while relative error is
  largest for very close events, where a small timing error is a large share of
  the distance.

**RQ4. What km-per-second factor links S-P time to distance, and how certain is
it?**

- **Variables:** event-level medians of S-P time and source distance (one row
  per `source_id`).
- **Analysis:** bootstrap over earthquakes (1,000 resamples) to obtain the slope
  of distance versus S-P time with a 95% percentile interval. For an assumed
  Vp/Vs ratio of 1.73, convert the slope into an implied P-wave velocity
  (`Vp = slope * (Vp/Vs - 1)`).
- **Hypothesis:** the slope is close to 8 km/s, consistent with typical crustal
  velocities.
- **Limit:** the Vp/Vs ratio is an assumption used only for the conversion; the
  slope itself does not depend on it. `source_distance_km` is epicentral
  distance, so depth is ignored to first order.

**RQ5. Can local magnitude (ML) be estimated from SNR, distance, and depth for
earthquakes not seen during fitting?**

- **Subset:** same ML traces as RQ2, with traces kept as rows and split by
  `source_id`.
- **Models:** mean baseline, linear regression, and gradient boosting using
  trace SNR, log-transformed distance, and depth.
- **Evaluation:** held-out MAE, RMSE, and R² on unseen earthquakes.
- **Hypothesis:** magnitude is partly recoverable from SNR once distance is
  known, and a flexible model may beat the linear one.
- **Limit:** SNR is derived from amplitude, so a good score is partly expected
  and should not be presented as an independent physical discovery.

**RQ6. For which combinations of magnitude and distance do traces become
low-SNR?**

- **Variables:** trace SNR summary, `source_magnitude`, `source_distance_km`.
- **Analysis:** define low SNR as below 10 dB; compute the share of low-SNR
  traces in each magnitude-by-distance cell (cells with fewer than 30 traces are
  masked) and show the result as a heat map.
- **Hypothesis:** the low-SNR share rises with distance and falls with
  magnitude, so small, distant events dominate the weak traces.

## Optional extension questions (need `merge.hdf5`)

These use real waveforms. A balanced random sample (default 2,000 traces per
class) is read from the HDF5 file in chunks, so the full file never has to fit in
memory. Splits are grouped (by `source_id` for earthquakes, by trace name for
noise).

**RQ7. How do the FFT spectra of earthquake and noise traces differ?**

- **Features:** relative energy in seven frequency bands between 0.5 and 50 Hz,
  total power, spectral centroid, and dominant frequency, computed after removing
  the mean and applying a Hann window and averaging over the three components.
- **Output:** average log-amplitude spectrum for each class and a table of mean
  features by class.
- **Hypothesis:** earthquakes carry relatively more energy in the 2-10 Hz range
  than background noise.

**RQ8. Can FFT features separate earthquakes from noise, and does spectral shape
add information beyond plain signal energy?**

- **Models:** a logistic regression using only total power (energy-only baseline)
  versus a random forest using all FFT features.
- **Evaluation:** held-out accuracy, precision, recall, F1, ROC AUC, confusion
  matrices, and random-forest feature importance.
- **Hypothesis:** the full-spectrum model beats the energy-only baseline.
- **Limit:** each record is a 60 s window that includes pre-event noise, so this
  is easier than real-time detection. The accuracy must not be read as an
  operational detector score.

## Decision and limits

RQ1 and RQ2 remain the core of the paper: RQ1 studies a timing-based distance
signal, while RQ2 studies how magnitude relates to the quality of recorded
earthquake traces after distance is considered. RQ3-RQ6 deepen those two
questions using the same metadata and the same event-level split, and can be
included as extra sections or an appendix. RQ7-RQ8 should be reported only if
the waveform file is actually obtained and the analysis is run on it. The paper
should not claim FFT or raw-waveform ML results otherwise.

Method safeguards used throughout:

- every train/test split is done by earthquake (`source_id`), never by trace;
- RQ2 regression uses one observation per event to avoid inflated significance;
- only ML magnitudes are used, since magnitude scales are not comparable;
- results from the synthetic demo mode (`--demo`) only check that the code runs
  and must never be cited as findings.

Initial model estimates and figures are generated by `src/analysis.py`
(RQ1-RQ2), `src/extended_analysis.py` (RQ3-RQ6), and `src/waveform_fft.py`
(RQ7-RQ8), all started through `src/run_all.py`, and are reproducible through
the `Snakefile`. Review missing and implausible values, model assumptions, and
event-level uncertainty estimates before treating the outputs as final
conclusions.

## Related primary source

- Mousavi, S. M., Sheng, Y., Zhu, W., and Beroza, G. C. (2019). “STanford
  EArthquake Dataset (STEAD): A Global Data Set of Seismic Signals for AI.”
  *IEEE Access*. [doi:10.1109/ACCESS.2019.2947848](https://doi.org/10.1109/ACCESS.2019.2947848).
- Official dataset repository and data-access notes:
  [smousavi05/STEAD](https://github.com/smousavi05/STEAD).