# Attainable AUC under competing events

This folder contains the code entry points for Sections 6 and 7 and Supplement S4 and S5. It also contains a standalone R function for the primary-only AUC ceiling.

## Use the AUC ceiling in R

Copy `attainable_auc.R` to your project and source it. The function uses base R. Run the synthetic example from the project root with `Rscript reproduction/example.R`.

```r
source("reproduction/attainable_auc.R")
attainable_auc(time, cause, horizon = 5, theta = c(0, .5, 1))
```

Use numeric follow-up times in the same units as the horizon. Code censored observations as 0, primary events as 1 and competing events as 2. The sample needs follow-up through the horizon, with primary events and controls by that horizon. The function returns one ceiling per supplied Clayton dependence parameter. A value of zero assumes latent event-time independence. The ceiling corresponds to the best discrimination achievable using the latent primary event time. Its value depends on the supplied dependence assumption.

The estimator is for independent subjects under independent right censoring. It uses the paper’s grouped-time reconstruction and places censoring after events when they share a recorded time. The NHANES scripts use the study-specific weighted, covariate-conditional analysis.

## Prepare the reproduction inputs

The Git checkout contains the estimators, analysis scripts and table templates.
The standalone R example and simulation refit work with the checked-in files.
The saved-results commands and NHANES refits require the separate reproduction
bundle, `attainable-auc-code.zip`. Copy its inputs into a local checkout with:

```sh
python3 reproduction/stage_inputs.py /path/to/attainable-auc-code.zip
```

This unpacks the survey inputs and saved results into ignored directories.
The two data-source manifests below record where the public-use data came from.

## Rebuild the published results

From the project root:

```sh
python3 reproduction/simulation.py --output reproduced/simulation
python3 reproduction/nhanes.py --output reproduced/nhanes
```

These commands read the saved simulation summaries and survey fits, then regenerate the TeX tables and the two NHANES model-fit figures used in the supplement. Both write to new output directories. The NHANES figures use base R. The CSVs retain the unrounded results.

## Refit the analyses

Use Python 3.13 with `pip install -r requirements.txt`, plus R for the NHANES figures.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 reproduction/simulation.py --output reproduced/simulation-refit --refit --workers 4
python3 reproduction/nhanes.py --output reproduced/nhanes-refit --refit --workers 4
```

The simulation refit runs the five reported settings and uses 2,000 paired draws wherever coverage is reported. It uses the saved numerical targets and the original random-number streams. A full refit performs 4.8 million bootstrap fits. To check the workflow on one simulated dataset per setting, add `--replications 1` and use a different output directory. The simulation multiprocessing path uses `fork` on macOS or Linux.

The NHANES refit uses the prepared continuous NHANES public-use extract and the NHANES III public-use interview and linked mortality files. It refits the stated sensitivity specifications and deletes each survey sampling unit in turn. Data sources and download URLs are recorded in `research/nhanes_2026/download_manifest.json` and `research/nhanes_2026/empirical/nhanes3_weak_v1/SOURCES.json`.

The scripts reuse the estimation routines in `research/nhanes_2026/`. Table layouts are kept in `reproduction/templates/`.
