"""IID primary-only Clayton sensitivity estimator with explicit within-bin completion.

New implementation; historical research/clayton_estimation.py is preserved.
Read METHOD_REPORT.md before use. No survey/conditional-censoring inference.
"""
from collections import Counter
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre


class FitError(ValueError):
    """A scientifically or numerically inadmissible fit; never silently discard."""


def observed_distribution(time, cause, horizon):
    time, cause = np.asarray(time, dtype=float), np.asarray(cause)
    if time.ndim != 1 or cause.ndim != 1 or not len(time) or len(time) != len(cause):
        raise FitError('nonempty_equal_length_vectors')
    if np.any(~np.isfinite(time)) or np.any(time < 0) or not np.all(np.isin(cause, [0, 1, 2])):
        raise FitError('finite_nonnegative_time_and_known_cause_0_1_2_required')
    if not np.isfinite(horizon) or horizon <= 0:
        raise FitError('positive_finite_horizon_required')
    if np.max(time) < horizon:
        raise FitError('horizon_beyond_observed_support')
    order = np.argsort(time, kind='stable')
    tt, cc = time[order], cause[order]
    unique, starts, counts = np.unique(tt, return_index=True, return_counts=True)
    risk = len(time) - starts
    n1 = np.add.reduceat((cc == 1).astype(int), starts)
    n2 = np.add.reduceat((cc == 2).astype(int), starts)
    nc = counts - n1 - n2
    # Event-before-censoring convention at a recording tie. Censoring survival
    # at h is left-continuous, so administrative censoring exactly at h is okay.
    preh = unique < horizon
    den = risk - n1 - n2
    if np.any(preh & (nc > 0) & (den <= nc)):
        raise FitError('zero_censoring_survival_before_horizon')
    use=preh & (den > 0)
    g = np.prod(1 - nc[use] / den[use])
    select = ((n1 + n2) > 0) & (unique <= horizon)
    if not np.any(select):
        raise FitError('no_primary_cases')
    risk, n1, n2 = risk[select], n1[select], n2[select]
    d = n1 + n2
    if np.any(d >= risk):
        raise FitError('zero_event_survival_at_or_before_horizon')
    da = -np.log1p(-d / risk)
    a_after = np.cumsum(da)
    a_before = np.r_[0., a_after[:-1]]
    survival = np.exp(-a_after)
    before = np.exp(-a_before)
    p = n1 / d
    df = before * (-np.expm1(-da))
    f1, f2 = p * df, (1-p) * df
    mu = float(f1.sum())
    if not 0 < mu < 1:
        raise FitError('both_primary_cases_and_controls_required')
    return dict(time=unique[select], risk=risk, n1=n1, n2=n2,
                survival=survival, before=before, df=df, df1=f1, df2=f2,
                a_before=a_before, a_after=a_after, da=da, p=p,
                horizon=float(horizon), n=len(time), censoring_survival_left=float(g),
                primary_incidence=mu, competing_incidence=float(f2.sum()),
                mixed_cause_bins=int(np.sum((n1 > 0) & (n2 > 0))),
                event_censor_ties=int(np.sum((nc > 0) & ((np.add.reduceat((cc != 0).astype(int), starts)) > 0) & (unique <= horizon))))


def _logdiff(a, b):
    """log(exp(a)-exp(b)), for a>b; equal inputs produce -inf."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return a + np.log(-np.expm1(b-a))


def _margins(observed, theta):
    p, da = observed['p'], observed['da']
    if theta == 0:
        return -np.cumsum(p*da), -np.cumsum((1-p)*da)
    ld = theta*observed['a_after'] + np.log(-np.expm1(-theta*da))
    out=[]
    for shares in (p, 1-p):
        inc=np.full(len(p), -np.inf)
        good=shares > 0
        inc[good] = ld[good] + np.log(shares[good])
        logb=np.logaddexp.accumulate(np.r_[0., inc])[1:]
        out.append(-logb/theta)
    return out


@lru_cache(maxsize=12)
def _gauss(nodes):
    x, w = roots_legendre(nodes)
    return (x+1)/2, w/2


def reconstruct(observed, theta, nodes=16, tolerance=2e-7, max_nodes=2048):
    """Return B (ranking_auc), C0 (oracle_auc) and compatibility diagnostics.

    Integrates on primary latent survival quantiles, with deterministic Gaussian
    nodes per bin; doubles nodes to check probability and functional precision.
    Sensitivity theta is specified, never estimated. Errors raise FitError.
    """
    if not np.isfinite(theta) or theta < 0:
        raise FitError('finite_nonnegative_theta_required')
    if not isinstance(nodes, (int, np.integer)) or nodes < 4 or max_nodes < 2*nodes:
        raise FitError('nodes_integer_at_least_4_and_max_nodes_at_least_twice_nodes')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise FitError('positive_finite_tolerance_required')
    logl1, logl2 = _margins(observed, theta)
    l1, l2 = np.exp(logl1), np.exp(logl2)
    if np.any(l1 <= 0) or np.any(l2 <= 0):
        raise FitError('latent_margin_underflow')
    if theta == 0:
        rebuilt=np.exp(logl1+logl2)
    else:
        # Copula diagonal in log scale without overflowing powers.
        b1,b2=-theta*logl1,-theta*logl2
        bsum=np.logaddexp(b1,b2)
        logtotal=bsum+np.log1p(-np.exp(-bsum))
        small=np.maximum(b1,b2)<500
        logtotal[small]=np.log1p(np.expm1(b1[small])+np.expm1(b2[small]))
        rebuilt=np.exp(-logtotal/theta)
    compatibility=float(np.max(np.abs(rebuilt-observed['survival'])))
    if compatibility > 2e-8:
        raise FitError('copula_reconstruction_precision')
    logpre=np.r_[0., logl1[:-1]]
    masses=np.exp(logpre)*(-np.expm1(logl1-logpre))
    ix=np.flatnonzero(masses > 0)
    mu=observed['primary_incidence']
    previous=None
    nquad=nodes
    while nquad <= max_nodes:
        u, w = _gauss(nquad)
        m=masses[ix, None]
        # log1p retains tiny within-bin margin decrements.
        h=-logpre[ix,None]-np.log1p(-(-np.expm1(logl1[ix]-logpre[ix]))[:,None]*u)
        dh=h+logpre[ix,None]
        share=observed['p'][ix,None]
        if np.any(share <= 0):
            raise FitError('primary_mass_without_primary_hazard')
        if theta == 0:
            a=observed['a_before'][ix,None]+dh/share
        else:
            delta=theta*h+np.log(-np.expm1(-theta*dh))-np.log(share)
            a=np.logaddexp(theta*observed['a_before'][ix,None],delta)/theta
        q=np.exp((theta+1)*(h-a))
        if np.any(~np.isfinite(q)) or np.max(q) > 1+2e-8:
            raise FitError('invalid_fitted_posterior')
        q=np.minimum(q,1.)
        mass=np.broadcast_to(m*w, q.shape).ravel()
        qq=q.ravel()
        cases=mass*qq
        reconstructed_mu=float(cases.sum())
        ranking=float((np.sum(cases*np.exp(-h).ravel())-mu*mu/2)/(mu*(1-mu)))
        score=np.r_[0.,qq]; weights=np.r_[l1[-1],mass]
        order=np.argsort(score, kind='stable'); score=score[order]; weights=weights[order]
        cumw=np.cumsum(weights)-weights
        cumq=np.cumsum(weights*score)-weights*score
        e=2*np.sum(weights*(score*cumw-cumq))
        oracle=float(.5+e/(4*mu*(1-mu)))
        value=np.array([ranking,oracle,reconstructed_mu])
        error=np.inf if previous is None else float(np.max(np.abs(value-previous)))
        if previous is not None and error <= tolerance and abs(reconstructed_mu-mu) <= tolerance:
            break
        previous=value
        nquad*=2
    else:
        raise FitError('quadrature_precision_not_reached')
    if not (.5-1e-7 <= oracle <= 1+1e-7 and -1e-7 <= ranking <= oracle+5*tolerance):
        raise FitError('inadmissible_auc')
    f2=observed['competing_incidence']
    return dict(theta=float(theta), s1=l1, s2=l2, posterior=qq, primary_mass=mass,
                primary_incidence=mu, competing_incidence=f2, survival=float(observed['survival'][-1]),
                ranking_auc=ranking, oracle_auc=oracle,
                w=float((ranking*(1-mu)-observed['survival'][-1])/f2) if f2 > 0 else None,
                compatibility_error=compatibility,
                probability_error=float(abs(mu+f2+observed['survival'][-1]-1)),
                primary_incidence_quadrature_error=float(abs(reconstructed_mu-mu)),
                quadrature_change=error, quadrature_nodes=nquad,
                horizon=observed['horizon'], mixed_cause_bins=observed['mixed_cause_bins'])


def fit(time, cause, horizon, theta=(0., 1., 2.), **kwargs):
    """All dependence values share one fitted observed law."""
    observed=observed_distribution(time,cause,horizon)
    return [reconstruct(observed,float(x),**kwargs) for x in np.atleast_1d(theta)]


def bootstrap(time, cause, horizon, theta=(0., 1., 2.), repetitions=199, seed=20261015, **kwargs):
    """IID subject bootstrap. No replacement for failed resamples.

    Return every attempt. Any failure suppresses SE/percentile intervals. These
    exploratory intervals have no general validated coverage guarantee.
    """
    if not isinstance(repetitions,int) or repetitions < 2:
        raise FitError('bootstrap_repetitions_integer_at_least_2')
    time=np.asarray(time); cause=np.asarray(cause)
    point=fit(time,cause,horizon,theta,**kwargs)
    rng=np.random.default_rng(seed); records=[]; values=[]
    for b in range(repetitions):
        ix=rng.integers(0,len(time),len(time))
        try:
            result=fit(time[ix],cause[ix],horizon,theta,**kwargs)
            row=[x['ranking_auc'] for x in result]
            records.append(dict(replicate=b+1,status='ok',ranking_auc=row))
            values.append(row)
        except (FitError,ArithmeticError,FloatingPointError) as exc:
            records.append(dict(replicate=b+1,status='failed',reason=str(exc)))
    failures=Counter(x['reason'] for x in records if x['status']=='failed')
    valid=len(values)==repetitions
    return dict(point=[x['ranking_auc'] for x in point],theta=list(map(float,np.atleast_1d(theta))),
                repetitions=repetitions,seed=seed,failures=repetitions-len(values),
                failure_reasons=dict(failures), records=records,
                interval_status='exploratory_all_resamples_usable' if valid else 'withheld_any_failed_resample',
                se=np.std(values,axis=0,ddof=1).tolist() if valid else None,
                percentile_95=np.quantile(values,[.025,.975],axis=0).T.tolist() if valid else None)
