"""Reproduce the five simulation settings reported in Supplement S4."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import json
from multiprocessing import get_context
from pathlib import Path
import sys

from _tables import RESEARCH, paper_table, read_csv, write_csv


SIMULATIONS = RESEARCH / "simulations"
SETTINGS = {
    "exp_n500_censor": "Primary-only, independent",
    "clayton_correct": "Primary-only, dependent",
    "independent_baseline": "Partial signal, independent",
    "dependent_baseline": "Partial signal, dependent",
    "clayton_assume_independent": "Primary-only, wrong dependence",
}
METRICS = "ACDE"
DRAWS = 2000


def make_table(output, performance):
    rows = []
    for scenario, label in SETTINGS.items():
        group = [r for r in performance if r["scenario"] == scenario]
        bias = max(abs(float(r["bias"])) for r in group)
        prefix = f"{label} & {int(group[0]['requested'])} & {1000 * bias:.2f}"
        coverage = [r"\multicolumn{3}{c}{No intervals evaluated}"]
        if group[0]["bootstrap_draws"]:
            coverage = [coverage_range(group, metrics) for metrics in ("A", "C", "DE")]
        rows.append(" & ".join([prefix, *coverage]) + r" \\")
    paper_table(output, "simulation-summary.tex", rows)


def coverage_range(group, metrics):
    values = [Decimal(r["hits"]) * 100 / Decimal(r["requested"])
              for r in group if r["metric"] in metrics]
    lo, hi = (str(x.quantize(Decimal(".1"), rounding=ROUND_HALF_UP))
              for x in (min(values), max(values)))
    return lo if lo == hi else f"{lo}--{hi}"


def saved_performance():
    rows = read_csv(RESEARCH / "bootstrap_coverage_2000" / "performance.csv")
    performance = [
        {key: r[key] for key in ("scenario", "signal", "metric", "requested", "bootstrap_draws",
                                 "bias", "hits", "coverage")}
        for r in rows if r["scenario"] in SETTINGS
    ]
    for row in performance:
        if int(row["bootstrap_draws"]) != DRAWS:
            raise ValueError(f"{row['scenario']} has an unexpected bootstrap count")
    for r in read_csv(SIMULATIONS / "joint_v1" / "outputs" / "performance.csv"):
        if r["scenario"] == "clayton_assume_independent":
            performance.append(dict(scenario=r["scenario"], signal=r["sigma"], metric=r["estimand"],
                                    requested=r["requested"], bootstrap_draws=0, bias=r["bias"],
                                    hits="", coverage=""))
    return performance


def refit_one(task):
    study, scenario, replication = task
    import numpy as np
    import run_joint as primary
    import study as partial

    is_primary = study == "primary"
    index = scenario["index"]
    n = scenario["n"]
    theta = scenario["fit_theta"]
    if is_primary:
        generation = np.random.default_rng([primary.study.SEED, 200, index, replication])
        law = scenario["law"]
        t1, t2 = primary.study.draw_times(generation, n, law)
        time, cause, _ = primary.study.observed_sample(generation, t1, t2, law, scenario["censor"])
        noise = np.random.default_rng([primary.SEED, 700, index, replication]).normal(size=n)
        marker = -np.log(t1)[:, None] + noise[:, None] * np.asarray(primary.SIGMAS)
        original_rng = generation
        original_count = scenario["bootstrap_replicates"]
    else:
        time, cause, marker, *_ = partial.generate(scenario, replication)
        original_rng = np.random.default_rng([partial.SEED, 30, 0, index, replication])
        original_count = scenario["bootstrap"]

    def fit(selected=slice(None), start=None):
        if is_primary:
            result = primary.joint.estimate(time[selected], cause[selected], marker[selected], 1., theta)
        else:
            result = partial.evaluate(time[selected], cause[selected], marker[selected], 1., theta, start)
        auc, ceiling = np.broadcast_arrays(result["A"], result["C"])
        return np.stack((auc, ceiling, ceiling - auc, auc / ceiling), axis=1), result.get("logpars")

    point, start = fit()
    draws = DRAWS if scenario["inference"] else 0
    if not draws:
        return scenario["name"], replication, point, None

    # Continue the streams that generated the published refits.
    seed = [2026101702, 810] if replication < 20 else [2026101803, 830]
    appended_rng = np.random.default_rng([*seed, int(not is_primary), index, replication])
    samples = [rng.integers(0, n, size=(count, n))
               for rng, count in [(original_rng, original_count), (appended_rng, draws - original_count)]]
    values = [fit(selected, start)[0] for batch in samples for selected in batch]
    interval = np.quantile(values, [.025, .975], axis=0, method="linear")
    return scenario["name"], replication, point, interval


def refit(workers, limit, output):
    import numpy as np
    for folder in ("joint_v1", "partial_copula_v1"):
        sys.path.insert(0, str(SIMULATIONS / folder))
    import study as partial

    jobs = []
    targets = {}
    for study, folder in [("primary", "joint_v1"), ("partial", "partial_copula_v1")]:
        base = SIMULATIONS / folder
        config = json.loads((base / "CONFIG.json").read_text())
        truth = json.loads((base / "reference_targets.json").read_text())["rows"]
        for s in config["scenarios"]:
            name = s["name"]
            if name not in SETTINGS:
                continue
            if study == "primary":
                signals = [str(v) for v in config["sigmas"]]
                selected = {str(r["sigma"]): r for r in truth if r["scenario"] == name}
            else:
                signals = config["keys"]
                selected = {r["key"]: r for r in truth if r["law"] == config["laws"][s["law"]]["name"]}
            targets[name] = (signals, np.array([[selected[k][v] for v in METRICS] for k in signals]))
            count = min(limit, s["replications"]) if limit else s["replications"]
            jobs.extend((study, s, replication) for replication in range(count))

    for theta in (0., 1.):
        for gamma in (.6, .8):
            partial.table(theta, gamma)
    results = defaultdict(list)
    with (output / "replications.jsonl").open("w") as file:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            for completed, (name, replication, point, interval) in enumerate(pool.map(refit_one, jobs), 1):
                record = dict(scenario=name, replication=replication, point=point.tolist(),
                              interval=None if interval is None else interval.tolist())
                file.write(json.dumps(record, allow_nan=False) + "\n")
                results[name].append((point, interval))
                if completed % 25 == 0 or completed == len(jobs):
                    print(f"Refitted {completed}/{len(jobs)} simulation datasets", flush=True)

    performance = []
    for name, (signals, truth) in targets.items():
        points, intervals = zip(*results[name])
        bias = np.mean(points, axis=0) - truth
        available = intervals[0] is not None
        if available:
            joint = np.array(intervals)
            hits = ((joint[:, 0] <= truth) & (truth <= joint[:, 1])).sum(axis=0)
        for j, signal in enumerate(signals):
            for k, metric in enumerate(METRICS):
                performance.append(dict(
                    scenario=name, signal=signal, metric=metric, requested=len(points),
                    bootstrap_draws=DRAWS if available else 0, bias=bias[j, k],
                    hits=int(hits[j, k]) if available else "",
                    coverage=hits[j, k] / len(points) if available else "",
                ))
    return performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--refit", action="store_true", help="Regenerate datasets and refit the simulations")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent datasets with --refit")
    parser.add_argument("--replications", type=int, help="Smoke run with this many datasets per setting")
    args = parser.parse_args()
    if args.workers < 1 or (args.replications is not None and (not args.refit or args.replications < 1)):
        parser.error("Use positive counts and specify --replications only with --refit")
    args.output.mkdir(parents=True, exist_ok=False)
    performance = refit(args.workers, args.replications, args.output) if args.refit else saved_performance()
    write_csv(args.output / "simulation-results.csv", performance)
    if args.replications is None:
        make_table(args.output, performance)


if __name__ == "__main__":
    main()
