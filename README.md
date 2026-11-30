# STEAD capstone: what can seismic metadata and waveforms tell us?

Dataset: [STEAD - Stanford Earthquake Dataset](https://www.kaggle.com/datasets/isevilla/stanford-earthquake-dataset-stead)
(~1.2 M three-component, 60 s, 100 Hz traces: local earthquakes and noise).

## Research questions

| # | Question | Data | Method | Output |
|---|----------|------|--------|--------|
| RQ1 | Can the distance to an earthquake be estimated from the S-P arrival time? Do curvature or depth help? | CSV | linear / quadratic / depth-aware fits, split by `source_id` | `rq1_*` |
| RQ2 | How much does SNR rise per unit of ML magnitude after adjusting for distance and depth? | CSV | event-level regression with 95 % CI | `rq2_*` |
| RQ3 | Where (at which distances) is the S-P distance estimate best / worst? | CSV | MAE per distance range on held-out events | `rq3_*` |
| RQ4 | What km-per-second factor links S-P time to distance, and how certain is it? | CSV | bootstrap over earthquakes; implied Vp for Vp/Vs = 1.73 | `rq4_*` |
| RQ5 | Can ML magnitude be estimated from SNR, distance and depth? | CSV | mean baseline vs linear vs gradient boosting, held-out events | `rq5_*` |
| RQ6 | For which magnitude / distance combinations do traces become low-SNR (< 10 dB)? | CSV | share of low-SNR traces per cell | `rq6_*` |
| RQ7 | How do earthquake and noise spectra differ? | HDF5 | FFT, band energies, mean spectra | `rq7_*` |
| RQ8 | Can FFT features separate earthquakes from noise, and does spectral shape add anything beyond plain energy? | HDF5 | energy-only logistic baseline vs random forest on FFT features, group-aware split | `rq8_*` |

RQ1-RQ6 need only the metadata CSV (`merge.csv.zip`). RQ7-RQ8 also need `merge.hdf5`;
a balanced random sample (default 2000 traces per class) is read, so memory use stays small.

## Layout

```
src/analysis.py           RQ1-RQ2 (original analysis)
src/extended_analysis.py  RQ3-RQ6
src/waveform_fft.py       RQ7-RQ8 (FFT + classifier)
src/synthetic.py          tiny fake STEAD-like data for demos and tests
src/run_all.py            one command for everything
tests/                    pytest checks (leakage-free split, FFT frequency, ...)
data/raw/                 put merge.csv.zip and merge.hdf5 here (not committed)
results/tables, results/figures   generated outputs
```

## How to run

```bashё
pip install -r requirements.txt
python -m pytest                                   # sanity checks, ~5 s
python src/run_all.py --demo                       # synthetic data, no download
python src/run_all.py --archive data/raw/merge.csv.zip                       # RQ1-RQ6
python src/run_all.py --archive data/raw/merge.csv.zip --hdf5 data/raw/merge.hdf5   # + RQ7-RQ8
```

## Method notes and limitations

- Traces of one earthquake are recorded at many stations. Every train/test split is done
  by earthquake (`source_id`), and the SNR regression is fitted on one row per event,
  otherwise metrics and p-values would be too optimistic.
- Only `ML` magnitudes are used for RQ2/RQ5/RQ6; magnitude types are not comparable.
- `source_distance_km` is epicentral distance, so S-P time ignores depth to first order;
  this is why RQ1 compares a depth-aware variant.
- RQ4 assumes Vp/Vs = 1.73 only to convert the slope into a P velocity; the slope itself is assumption-free.
- RQ5 is "magnitude from amplitude", so a good score is partly expected: SNR is amplitude-derived.
- RQ8 uses the full 60 s window. Earthquake traces contain pre-event noise, so the task is easier
  than real-time detection; do not read the accuracy as an operational detector score.
- Demo results come from synthetic data with hand-set relationships. They only prove the code
  runs; they are not seismology findings.
