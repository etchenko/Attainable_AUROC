"""IID primary-only ceiling-relative assessment; see PROTOCOL.md.

The clinical-marker AUC uses marginal IPCW and all noncases as controls.
The latent benchmark is the existing grouped Clayton posterior-optimal C0.
No survey or partial-signal estimation is supplied by this module.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ESTIMATOR_PATH = Path(__file__).resolve().parents[2] / "methods/grouped_clayton.py"
spec = importlib.util.spec_from_file_location("joint_grouped_clayton", ESTIMATOR_PATH)
ceiling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ceiling)


def marker_matrix(marker, n):
    m = np.asarray(marker, float)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or m.shape[0] != n or not m.shape[1] or not np.isfinite(m).all():
        raise ValueError("finite_marker_columns_and_matching_rows_required")
    return m


def ipcw_weights(time, cause, horizon):
    """Event-before-censor recording ties; G(h-) retains administrative follow-up."""
    t, c = np.asarray(time, float), np.asarray(cause)
    if t.ndim != 1 or c.ndim != 1 or not len(t) or len(t) != len(c):
        raise ValueError("nonempty_equal_length_time_cause_required")
    if not np.isfinite(t).all() or (t < 0).any() or not np.isin(c, [0, 1, 2]).all():
        raise ValueError("finite_nonnegative_time_known_cause_required")
    if not np.isfinite(horizon) or horizon <= 0 or t.max() < horizon:
        raise ValueError("positive_horizon_with_observation_support_required")
    order = np.argsort(t, kind="stable")
    tt, cc = t[order], c[order]
    u, starts, counts = np.unique(tt, return_index=True, return_counts=True)
    events = np.add.reduceat((cc != 0).astype(int), starts)
    nc = counts-events
    denominator = len(t)-starts-events
    before_h = u < horizon
    if np.any(before_h & (nc > 0) & (denominator <= nc)):
        raise ValueError("zero_censoring_support_before_horizon")
    factors = np.ones(len(u))
    use = before_h & (nc > 0)
    factors[use] = 1-nc[use]/denominator[use]
    g_before = np.r_[1., np.cumprod(factors)[:-1]]
    g_h = float(np.prod(factors))
    g = np.empty(len(t))
    g[order] = np.repeat(g_before, counts)
    a, b = np.zeros(len(t)), np.zeros(len(t))
    primary = (c == 1) & (t <= horizon)
    competing = (c == 2) & (t <= horizon)
    free = (t > horizon) | ((t == horizon) & (c == 0))
    a[primary] = 1/g[primary]
    b[competing] = 1/g[competing]
    b[free] = 1/g_h
    if not a.sum() > 0 or not b.sum() > 0:
        raise ValueError("positive_weighted_cases_and_controls_required")
    return a, b, g_h


def weighted_auc(marker, case_weight, control_weight):
    """Weighted pair concordance with half credit for cross-group score ties."""
    a, b = np.asarray(case_weight), np.asarray(control_weight)
    m = marker_matrix(marker, len(a))
    case, control = a > 0, b > 0
    result = []
    for col in m.T:
        order = np.argsort(col[control], kind="stable")
        controls = col[control][order]
        cum = np.r_[0., np.cumsum(b[control][order])]
        left = np.searchsorted(controls, col[case], side="left")
        right = np.searchsorted(controls, col[case], side="right")
        value = np.dot(a[case], (cum[left]+cum[right])/2)/(a.sum()*b.sum())
        result.append(float(value))
    return np.asarray(result)


def observed_auc(time, cause, marker, horizon):
    a, b, g = ipcw_weights(time, cause, horizon)
    return weighted_auc(marker, a, b), dict(case_mass=float(a.sum()/len(a)),
                                          control_mass=float(b.sum()/len(b)),
                                          censor_survival=g)


def estimate(time, cause, marker, horizon, theta=0., nodes=8):
    m = marker_matrix(marker, len(time))
    observed = ceiling.observed_distribution(time, cause, horizon)
    fitted = ceiling.reconstruct(observed, theta, nodes=nodes)
    a, diagnostics = observed_auc(time, cause, m, horizon)
    c = float(fitted["oracle_auc"])
    return dict(A=a, C=c, D=c-a, E=a/c, B=float(fitted["ranking_auc"]),
                diagnostics=diagnostics, fit=fitted)


def bootstrap_summary(a, c):
    """Rows must be paired draws, not independently resampled components."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    if a.ndim == 1:
        a = a[:, None]
    if len(a) != len(c) or len(c) < 2:
        raise ValueError("paired_bootstrap_samples_required")
    result = []
    for j in range(a.shape[1]):
        x = a[:, j]
        values = dict(A=x, C=c, D=c-x, E=x/c)
        row = {}
        for key, v in values.items():
            limits = np.quantile(v, [.025, .975])
            row[key] = dict(se=float(v.std(ddof=1)), low=float(limits[0]), high=float(limits[1]))
        cov = np.cov(x, c, ddof=1)
        row["covariance_AC"] = float(cov[0, 1])
        row["correlation_AC"] = float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])) if cov[0, 0]*cov[1, 1] > 0 else None
        naive_d = np.sqrt(cov[0, 0]+cov[1, 1])
        am, cm = x.mean(), c.mean()
        naive_e = np.sqrt(cov[0, 0]/cm**2+am**2*cov[1, 1]/cm**4)
        row["ignore_covariance_se_ratio_D"] = float(naive_d/row["D"]["se"]) if row["D"]["se"] > 0 else None
        row["ignore_covariance_se_ratio_E"] = float(naive_e/row["E"]["se"]) if row["E"]["se"] > 0 else None
        result.append(row)
    return result


def bootstrap_joint(time, cause, marker, horizon, theta=0., repetitions=199, seed=2026101602):
    if not isinstance(repetitions, (int, np.integer)) or repetitions < 2:
        raise ValueError("at_least_two_integer_repetitions_required")
    t, c = np.asarray(time), np.asarray(cause)
    m = marker_matrix(marker, len(t))
    point = estimate(t, c, m, horizon, theta)
    rng = np.random.default_rng(seed)
    records = []
    for i in range(repetitions):
        index = rng.integers(0, len(t), len(t))
        try:
            fit = estimate(t[index], c[index], m[index], horizon, theta)
            records.append(dict(replication=i, status="success", A=fit["A"].tolist(), C=fit["C"]))
        except Exception as exc:
            records.append(dict(replication=i, status="failure", reason=str(exc)))
    failures = sum(r["status"] != "success" for r in records)
    summary = None if failures else bootstrap_summary([r["A"] for r in records], [r["C"] for r in records])
    return dict(point=point, records=records, failures=failures, summary=summary,
                interval_status="withheld_after_failure" if failures else "eligible")
