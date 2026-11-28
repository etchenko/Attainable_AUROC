"""Full refit generic-stratum JKn; shared estimates, covariance and failures."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from fast import Layout, AGES, point, transform, inverse, reference

THETA = (0., .5, 1., 2., 4.)


@dataclass
class SurveyData:
    layout: Layout
    units: np.ndarray
    stats: np.ndarray
    domain_n: np.ndarray
    counts: dict


def prepare(frame, specification=None):
    """Full positive-weight design, with zero domain contribution outside it.

    frame columns age,month,cause,weight,stratum,psu,domain, optional count.
    weight is the per-row total weight; count is physical subjects represented.
    Public NHANES rows have count=1. No record outside the domain is dropped
    from the PSU inventory or degrees-of-freedom accounting.
    """
    layout = Layout(specification or reference.Specification())
    f = frame.loc[frame.weight > 0].copy()
    if not len(f) or np.any(~np.isfinite(f.weight)):
        raise reference.MethodError('positive_finite_full_survey_weights_required')
    if 'count' not in f:
        f['count'] = 1.
    units = f[['stratum', 'psu']].drop_duplicates().sort_values(['stratum', 'psu']).to_numpy()
    lookup = {tuple(v): i for i, v in enumerate(units)}
    ix = np.array([lookup[v] for v in f[['stratum', 'psu']].itertuples(index=False, name=None)])
    use = f.domain.to_numpy(bool)
    a, m, c = (f[k].to_numpy()[use] for k in ['age', 'month', 'cause'])
    if (np.any(~np.isfinite(a)) or np.any(a != np.floor(a)) or np.any(a < 40)
            or np.any(a > 79) or np.any(~np.isfinite(m)) or np.any(m != np.floor(m))
            or np.any(m < 0) or not np.all(np.isin(c, [0, 1, 2]))):
        raise reference.MethodError('invalid_complete_horizon_domain_records')
    if np.any((c == 0) & (m <= layout.spec.horizon)):
        raise reference.MethodError('survey_complete_horizon_support_required')
    # Common scaling keeps cancellation errors small, without changing an estimate.
    scale = float(f.weight.sum()/f['count'].sum())
    w = f.weight.to_numpy()[use]/scale
    u = ix[use]; aa = a.astype(int)-40; mm = m.astype(int); cc = c.astype(int)
    ev = np.zeros((len(units), 40, layout.spec.horizon+1, 2))
    alive = np.zeros((len(units), 40))
    early = (cc != 0) & (mm <= layout.spec.horizon)
    np.add.at(ev, (u[early], aa[early], mm[early], cc[early]-1), w[early])
    np.add.at(alive, (u[~early], aa[~early]), w[~early])
    domain_n = np.bincount(u, weights=f['count'].to_numpy()[use], minlength=len(units))
    count = f['count'].to_numpy()[use]
    return SurveyData(layout, units, layout.pack(ev, alive), domain_n,
                      dict(n=float(count.sum()), primary=float(count[early & (cc == 1)].sum()),
                           competing=float(count[early & (cc == 2)].sum()),
                           full_n=float(f['count'].sum()), weight_scale=scale))


def analyze(data, theta=THETA, nodes=128, retain=True):
    layout = data.layout
    total = data.stats.sum(axis=0)
    fitted = layout.fit(total)
    estimates, law = point(layout, total, fitted['parameters'], theta, nodes)
    nt, nr = len(theta), len(data.units)
    reps = np.full((nr, nt, 4), np.nan)
    params = np.full((nr, 2, layout.p), np.nan)
    max_scores = np.full(nr, np.nan); iterations = np.full(nr, np.nan)
    factors = np.zeros(nr); failures = []; attempts = []
    for h in np.unique(data.units[:, 0]):
        select = np.flatnonzero(data.units[:, 0] == h); nh = len(select)
        if nh < 2:
            raise reference.MethodError('lonely_full_design_psu_stratum')
        subtotal = data.stats[select].sum(axis=0)
        for i in select:
            factors[i] = (nh-1)/nh
            replicate = total-data.stats[i]+(subtotal-data.stats[i])/(nh-1)
            try:
                fr = layout.fit(replicate, fitted['parameters'])
                reps[i] = point(layout, replicate, fr['parameters'], theta, nodes)[0]
                params[i] = fr['parameters']; max_scores[i] = fr['max_score']
                iterations[i] = sum(v['iterations'] for v in fr['attempts'])
                if len(fr['attempts']) > 1:
                    attempts.append(dict(replicate=int(i), attempts=fr['attempts']))
            except (reference.MethodError, np.linalg.LinAlgError, FloatingPointError) as exc:
                failures.append(dict(replicate=int(i), stratum=float(h),
                                     deleted_psu=float(data.units[i, 1]), error=str(exc)))
    represented = data.domain_n > 0
    df = int(represented.sum()-len(np.unique(data.units[represented, 0])))
    cov = np.full((nt, 4, 4), np.nan); tcov = cov.copy()
    low = np.full((nt, 4), np.nan); high = low.copy()
    interval_error = None
    if not failures and df > 0:
        diff = reps-estimates[None]
        cov = np.einsum('r,rti,rtj->tij', factors, diff, diff)
        try:
            center = transform(estimates)
            td = transform(reps)-center[None]
            tcov = np.einsum('r,rti,rtj->tij', factors, td, td)
            delta = student_t.ppf(.975, df)*np.sqrt(np.diagonal(tcov, axis1=1, axis2=2))
            low, high = inverse(center-delta), inverse(center+delta)
        except reference.MethodError as exc:
            interval_error = str(exc)
    answer = dict(theta=np.asarray(theta), estimates=estimates, covariance=cov,
                  transformed_covariance=tcov, low=low, high=high, df=df,
                  fitted=fitted, counts=data.counts, units=data.units,
                  full_strata=len(np.unique(data.units[:, 0])), full_psus=nr,
                  domain_psus=int(represented.sum()), failures=failures,
                  interval_error=interval_error, retry_attempts=attempts,
                  p_model=float(law.mass @ law.cause_incidence[:, 0]),
                  competing_model=float(law.mass @ law.cause_incidence[:, 1]),
                  A_model=law.model_age_auc(), nodes=nodes)
    if retain:
        answer.update(replicates=reps, replicate_parameters=params, factors=factors,
                      replicate_max_scores=max_scores, replicate_iterations=iterations,
                      total_stats=total)
    return answer


def nhanes_frame(path, horizon=120, assignment=None):
    f = pd.read_csv(path)
    age, months, vital, cause = (f[k].to_numpy() for k in
                                ['RIDAGEYR', 'PERMTH_INT', 'MORTSTAT', 'UCOD_LEADING'])
    base = ((age >= 40) & (age <= 79) & (f.ELIGSTAT.to_numpy() == 1)
            & np.isfinite(months) & np.isin(vital, [0, 1]))
    early = (vital == 1) & (months <= horizon)
    known = (~early | np.isfinite(cause)) if assignment is None else np.ones(len(f), bool)
    domain = base & known
    if np.any(base & (vital == 0) & (months <= horizon)):
        raise reference.MethodError('nhanes_living_support_short_of_included_bin_boundary')
    event = np.zeros(len(f), int)
    primary = early & np.isin(cause, [1, 5])
    competing = early & np.isfinite(cause) & ~np.isin(cause, [1, 5])
    if assignment == 'primary':
        primary |= early & ~np.isfinite(cause)
    elif assignment == 'competing':
        competing |= early & ~np.isfinite(cause)
    elif assignment is not None:
        raise reference.MethodError('unknown_cause_assignment')
    event[primary] = 1; event[competing] = 2
    # A later recorded death is known event-free through this horizon.
    safe_month = np.where(event == 0, np.maximum(months, horizon+1), months)
    return pd.DataFrame(dict(age=age, month=safe_month, cause=event, weight=f.weight,
                             stratum=f.SDMVSTRA, psu=f.SDMVPSU, domain=domain,
                             cycle=f.cycle, count=1))
