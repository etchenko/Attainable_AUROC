"""Reproduce the tables and fit figures for the two NHANES analyses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from _tables import RESEARCH, paper_table, write_csv


CONTINUOUS = RESEARCH / "empirical" / "ceiling_v1" / "survey_v1"
NHANES_III = RESEARCH / "empirical" / "nhanes3_weak_v1"
CONTINUOUS_SETTINGS = (
    "primary", "centered", "finer_time", "late_age", "horizon119", "horizon121",
    "missing_primary", "missing_competing",
)
III_SETTINGS = {
    "primary": "Primary",
    "static_age": "Static age effects",
    "finer_time": "Finer time baselines",
    "flexible_age": "Spline by time",
    "common_phase": "Common baseline plus phase",
    "centered": "Centered month completion",
    "missing_primary": "Unknown causes primary",
    "missing_competing": "Unknown causes competing",
    "horizon275": "Endpoint 275 months",
    "horizon277": "Endpoint 277 months",
}
METRICS = "ACDE"


def saved_fits():
    continuous = {
        setting: CONTINUOUS / "outputs" / (
            "development_primary_02" if setting == "primary" else f"empirical_{setting}"
        )
        for setting in CONTINUOUS_SETTINGS
    }
    iii = {setting: NHANES_III / "outputs" / setting for setting in III_SETTINGS}
    return continuous, iii


def refit(output, workers):
    continuous = {s: output / "continuous" / s for s in CONTINUOUS_SETTINGS}
    iii = {s: output / "nhanes3" / s for s in III_SETTINGS}
    jobs = [(CONTINUOUS / "empirical.py", s, d) for s, d in continuous.items()]
    jobs += [(NHANES_III / "analysis.py", s, d) for s, d in iii.items()]

    def run(job):
        script, setting, destination = job
        log = destination.with_suffix(".log")
        destination.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, str(script), "--setting", setting, "--output", str(destination)],
                stdout=stream, stderr=subprocess.STDOUT, env=env, check=False,
            )
        if result.returncode:
            raise RuntimeError(f"{destination.parent.name}/{setting} failed. See {log}")
        print(f"Refitted {destination.parent.name}/{setting}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))
    return continuous, iii


def fits_by_setting(directories):
    results = {name: json.loads((path / "RESULTS.json").read_text())
               for name, path in directories.items()}
    for name, fit in results.items():
        if fit["failures"]:
            raise RuntimeError(f"{name} has unsuccessful survey replicates")
    return results


def estimate_rows(fit, estimates, low, high, **identifiers):
    for theta, point, lo, hi in zip(fit["theta"], estimates, low, high, strict=True):
        row = dict(**identifiers, theta=theta)
        for key, value, a, b in zip(METRICS, point, lo, hi, strict=True):
            row.update({key: value, f"{key}_low": a, f"{key}_high": b})
        yield row


def interval_columns(row):
    return [f"{row[key]:.5f} [{row[key + '_low']:.5f}, {row[key + '_high']:.5f}]"
            for key in "CDE"]


def make_tables(output, continuous, iii):
    continuous_fits = fits_by_setting(continuous)
    iii_fits = fits_by_setting(iii)
    continuous_rows = [
        row for name, fit in continuous_fits.items()
        for row in estimate_rows(fit, fit["estimates"], fit["low"], fit["high"],
                                 setting=name, month=fit["specification"]["horizon"])
    ]
    iii_rows = [
        row for name, fit in iii_fits.items()
        for domain, age in enumerate(fit["lowers"])
        for horizon, month in enumerate(fit["ends"])
        for row in estimate_rows(fit, fit["estimates"][domain][horizon],
                                 fit["low"][domain][horizon], fit["high"][domain][horizon],
                                 setting=name, lower_age=age, month=month)
    ]
    write_csv(output / "continuous-results.csv", continuous_rows)
    write_csv(output / "nhanes3-results.csv", iii_rows)
    continuous_primary = [r for r in continuous_rows if r["setting"] == "primary"]
    iii_primary = {(r["lower_age"], r["month"], r["theta"]): r
                   for r in iii_rows if r["setting"] == "primary"}

    rows = [" & ".join([f"{r['theta']:g}", *interval_columns(r)]) + r" \\"
            for r in continuous_primary]
    paper_table(output, "nhanes-ceiling.tex", rows)

    rows = []
    thetas = iii_fits["primary"]["theta"]
    for theta in thetas:
        values = [iii_primary[70, month, theta]["C"] for month in (120, 180, 276)]
        final = iii_primary[70, 276, theta]
        values.extend([final["D"], final["E"]])
        rows.append("&".join([f"{theta:g}", *[f"{x:.5f}" for x in values]]) + r"\\")
    paper_table(output, "nhanes3-main.tex", rows)

    rows = []
    for age in (70, 65):
        if rows:
            rows.append(r"\midrule")
        for theta in thetas:
            row = iii_primary[age, 276, theta]
            rows.append("&".join([f"{age}--79", f"{theta:g}", *interval_columns(row)]) + r"\\")
    paper_table(output, "nhanes3-intervals.tex", rows)

    rows = []
    for name, label in III_SETTINGS.items():
        fit = iii_fits[name]
        values = fit["estimates"][0][2]
        values = [values[0][0], values[0][1], values[fit["theta"].index(.5)][1], values[0][3]]
        rows.append("&".join([label, *[f"{x:.5f}" for x in values]]) + r"\\")
    paper_table(output, "nhanes3-sensitivities.tex", rows)

    rows = []
    for label, years, row in [
        ("NHANES III", 10, iii_primary[70, 120, 0]),
        ("", 15, iii_primary[70, 180, 0]),
        ("", 23, iii_primary[70, 276, 0]),
        ("Continuous NHANES", 10, continuous_primary[0]),
    ]:
        metrics = [f"{row[key]:.3f}".removeprefix("0") for key in METRICS]
        rows.append(f"{label} & {years} & " + " & ".join(metrics) + r" \\")
    paper_table(output, "nhanes-age-summary.tex", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--refit", action="store_true", help="Refit both cohorts and all sensitivities")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent fits with --refit")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    continuous, iii = refit(output / "fits", args.workers) if args.refit else saved_fits()
    make_tables(output, continuous, iii)
    subprocess.run(
        ["Rscript", str(Path(__file__).with_name("nhanes_figures.R")),
         str(continuous["primary"] / "observable_fit.csv"),
         str(iii["primary"] / "observable_fit.csv"), str(output)],
        check=True,
    )


if __name__ == "__main__":
    main()
