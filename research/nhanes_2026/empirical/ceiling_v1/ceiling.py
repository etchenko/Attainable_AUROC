"""Reference conditional grouped-event model and age-informed Clayton ceiling.

This module has no NHANES reader, survey variance estimator or clinical predictor.
See PROTOCOL.md and METHOD.md. Inputs describe a complete-horizon domain.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import logsumexp, roots_legendre


class MethodError(ValueError):
    """Invalid scientific input, unsupported fit or failed numerical calculation."""


def age_basis(age):
    """Natural cubic age spline, using the construction in R splines::ns.

    Four columns; interior knots 50,60,70 and boundary knots 40,79. The
    independently run R reference checks the actual basis, not just its span.
    Extrapolation is deliberately disallowed for this domain-specific reference.
    """
    x = np.asarray(age, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or np.any((x < 40) | (x > 79)):
        raise MethodError('age_vector_must_be_finite_and_within_40_79')
    knots = np.array([40.] * 4 + [50., 60., 70.] + [79.] * 4)
    spline = BSpline(knots, np.eye(7), 3, extrapolate=False)
    constraints = spline.derivative(2)([40., 79.])[:, 1:]
    rotation, _ = qr(constraints.T, mode='full')
    return spline(x)[:, 1:] @ rotation[:, 2:]


@dataclass(frozen=True)
class Specification:
    horizon: int = 120
    cuts: tuple = (0, 12, 24, 48, 72, 96, 121)
    embedding: str = 'left'
    late_interaction: bool = False

    def __post_init__(self):
        if (isinstance(self.horizon, bool) or not isinstance(self.horizon, int)
                or self.horizon < 1):
            raise MethodError('positive_integer_recorded_horizon_required')
        c = np.asarray(self.cuts, dtype=float)
        if (len(c) < 2 or c[0] != 0 or c[-1] != self.horizon + 1
                or np.any(~np.isfinite(c)) or np.any(c != np.floor(c))
                or np.any(np.diff(c) <= 0)):
            raise MethodError('increasing_integer_cuts_from_zero_to_horizon_plus_one_required')
        if self.embedding not in ('left', 'centered'):
            raise MethodError('embedding_must_be_left_or_centered')
        if self.late_interaction and self.horizon < 60:
            raise MethodError('late_interaction_requires_horizon_at_least_60')

    @property
    def edges(self):
        v = np.arange(self.horizon + 2, dtype=float)
        if self.embedding == 'centered':
            v[1:] -= .5
        return v

    @property
    def breaks(self):
        return self.edges[np.asarray(self.cuts, dtype=int)]

    @property
    def intervals(self):
        return len(self.cuts) - 1

    @property
    def dimension(self):
        return self.intervals + 4 + int(self.late_interaction)

    def design(self, age):
        a = np.asarray(age, dtype=float)
        b = age_basis(a)
        labels = np.arange(self.horizon + 1)
        k = np.searchsorted(self.cuts, labels, side='right') - 1
        out = np.zeros((len(a), len(labels), self.dimension))
        out[:, np.arange(len(labels)), k] = 1.
        out[:, :, self.intervals:self.intervals + 4] = b[:, None, :]
        if self.late_interaction:
            out[:, :, -1] = ((a - 60.) / 20.)[:, None] * (labels >= 60)
        return out


@dataclass
class GroupedData:
    age: np.ndarray
    events: np.ndarray
    survivors: np.ndarray
    specification: Specification
    positive_records: int
    total_weight: float


def prepare_data(age, month, cause, weight=None, specification=None):
    """Aggregate complete-horizon records, retaining zero-month events.

    cause 1/2: known primary/competing death; a death after the horizon is a
    noncase. cause 0: known event-free follow-up beyond the last included bin,
    not an arbitrary right-censoring indicator. Zero weights are allowed for
    later replication, but this function does not create the full survey design.
    """
    spec = specification or Specification()
    a, m, c = (np.asarray(v, dtype=float) for v in (age, month, cause))
    if any(v.ndim != 1 for v in (a, m, c)) or not len(a) or not (len(a) == len(m) == len(c)):
        raise MethodError('nonempty_equal_length_vectors_required')
    w = np.ones(len(a)) if weight is None else np.asarray(weight, dtype=float)
    if w.shape != a.shape or np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise MethodError('finite_nonnegative_weights_with_positive_total_required')
    use = w > 0
    a, m, c, w = (v[use] for v in (a, m, c, w))
    age_basis(a)
    if np.any(~np.isfinite(m)) or np.any(m < 0) or np.any(m != np.floor(m)):
        raise MethodError('finite_nonnegative_integer_month_labels_required')
    if not np.all(np.isin(c, [0, 1, 2])):
        raise MethodError('known_cause_zero_one_two_required')
    if np.any((c == 0) & (m <= spec.horizon)):
        raise MethodError('complete_horizon_support_required_for_event_free_records')
    aa, ix = np.unique(a, return_inverse=True)
    events = np.zeros((len(aa), spec.horizon + 1, 2))
    early = (c != 0) & (m <= spec.horizon)
    np.add.at(events, (ix[early], m[early].astype(int), c[early].astype(int) - 1), w[early])
    survivors = np.bincount(ix[~early], weights=w[~early], minlength=len(aa))
    return GroupedData(aa, events, survivors, spec, len(a), float(w.sum()))


def _validate_grouped(data):
    a = np.asarray(data.age, dtype=float)
    age_basis(a)
    e, s = np.asarray(data.events), np.asarray(data.survivors)
    if (not len(a) or len(np.unique(a)) != len(a)
            or e.shape != (len(a), data.specification.horizon + 1, 2)
            or s.shape != (len(a),) or np.any(~np.isfinite(e))
            or np.any(~np.isfinite(s)) or np.any(e < 0) or np.any(s < 0)
            or e.sum() + s.sum() <= 0):
        raise MethodError('valid_nonnegative_grouped_counts_required')


def probabilities(parameters, age, specification=None):
    """Return integrated monthly cause probabilities and survival at the horizon."""
    spec = specification or Specification()
    x = spec.design(age)
    par = np.asarray(parameters, dtype=float)
    if par.shape != (2, spec.dimension) or not np.all(np.isfinite(par)):
        raise MethodError('two_finite_cause_coefficient_vectors_required')
    eta = np.einsum('amp,jp->amj', x, par)
    with np.errstate(over='raise', invalid='raise'):
        try:
            rates = np.exp(eta)
            total = rates.sum(axis=2)
            increments = total * np.diff(spec.edges)
            before = np.cumsum(increments, axis=1) - increments
            log_event = -before[:, :, None] + eta - np.log(total)[:, :, None]
            log_event += np.log(-np.expm1(-increments))[:, :, None]
        except FloatingPointError as exc:
            raise MethodError('hazard_numerical_range_exceeded') from exc
    if np.any(total <= 0) or np.any(~np.isfinite(log_event)):
        raise MethodError('positive_finite_hazards_required')
    return dict(log_event=log_event, log_survival=-increments.sum(axis=1),
                event=np.exp(log_event), survival=np.exp(-increments.sum(axis=1)),
                rates=rates, design=x, before=before, increments=increments)


def nll_gradient(parameters, data):
    """Average weighted negative log likelihood and analytic coefficient gradient."""
    spec = data.specification
    p = probabilities(np.reshape(parameters, (2, spec.dimension)), data.age, spec)
    counts, survivors = data.events, data.survivors
    denominator = float(counts.sum() + survivors.sum())
    nll = -(np.sum(counts * p['log_event']) + survivors @ p['log_survival']) / denominator
    x, h = p['design'], p['rates']
    exposure = h[:, :, :, None] * np.diff(spec.edges)[None, :, None, None] * x[:, :, None, :]
    before_gradient = np.cumsum(exposure, axis=1) - exposure
    z = p['increments']
    phi = np.empty_like(z)
    small = z < 1e-4
    phi[small] = -z[small] / 2 + z[small] ** 2 / 12 - z[small] ** 4 / 720
    with np.errstate(over='ignore'):
        phi[~small] = z[~small] / np.expm1(z[~small]) - 1
    correction = phi[:, :, None] * h / h.sum(axis=2)[:, :, None]
    both_counts = counts.sum(axis=2)
    gradient = np.einsum('am,amjp->jp', both_counts, before_gradient)
    gradient -= np.einsum('am,amj,amp->jp', both_counts, correction, x)
    gradient -= np.einsum('amj,amp->jp', counts, x)
    gradient += np.einsum('a,ajp->jp', survivors, exposure.sum(axis=1))
    return float(nll), (gradient / denominator).ravel()


def fit(data, starts=None, max_iterations=1200, score_tolerance=2e-7):
    """Unpenalized reference fit with logged deterministic starts and failure policy.

    Finite MLE support and age-design rank are required. A precision-loss status
    is accepted only if the saved average-weighted score meets the stated bound.
    No failed fit is replaced with another model or a clipped coefficient.
    """
    _validate_grouped(data)
    spec = data.specification
    if np.linalg.matrix_rank(np.c_[np.ones(len(data.age)), age_basis(data.age)]) < 5:
        raise MethodError('full_age_spline_rank_required')
    if data.survivors.sum() <= 0:
        raise MethodError('event_free_horizon_support_required_for_finite_fit')
    for lo, hi in zip(spec.cuts[:-1], spec.cuts[1:]):
        if np.any(data.events[:, lo:hi, :].sum(axis=(0, 1)) <= 0):
            raise MethodError('both_causes_required_in_each_baseline_interval_for_finite_fit')
    fraction = data.events.sum(axis=(0, 1)) / (data.events.sum() + data.survivors.sum())
    initial = np.zeros((2, spec.dimension))
    initial[:, :spec.intervals] = np.log(fraction / spec.edges[-1])[:, None]
    initial_list = [initial.ravel(), (initial + np.r_[np.full(spec.intervals, .2),
                    np.zeros(spec.dimension - spec.intervals)]).ravel()] if starts is None else starts
    attempts = []
    accepted = []
    for start in initial_list:
        start = np.asarray(start, dtype=float).ravel()
        if start.shape != (2 * spec.dimension,) or np.any(~np.isfinite(start)):
            raise MethodError('finite_start_with_correct_dimension_required')
        result = minimize(lambda b: nll_gradient(b, data), start, jac=True, method='BFGS',
                          options=dict(gtol=1e-9, maxiter=max_iterations))
        value, gradient = nll_gradient(result.x, data)
        score = float(np.max(np.abs(gradient)))
        okay = bool(np.isfinite(value) and score <= score_tolerance)
        attempts.append(dict(status=int(result.status), message=str(result.message),
                             iterations=int(result.nit), nll=value, max_score=score,
                             accepted=okay))
        if okay:
            accepted.append((value, result.x.copy()))
    if not accepted:
        raise MethodError('no_fit_met_score_tolerance: ' + str(attempts))
    value, coefficients = min(accepted, key=lambda v: v[0])
    # A small score alone can occur along a separation/divergence direction.
    # This is a local numerical guard, not a proof of a unique finite MLE.
    dimension = len(coefficients)
    hessian = np.empty((dimension, dimension))
    for j in range(dimension):
        step = np.zeros(dimension); step[j] = 1e-4
        hessian[:, j] = (nll_gradient(coefficients + step, data)[1]
                         - nll_gradient(coefficients - step, data)[1]) / 2e-4
    symmetry_error = float(np.max(abs(hessian - hessian.T)))
    eigenvalues = np.linalg.eigvalsh((hessian + hessian.T) / 2)
    if (symmetry_error > 1e-6 or eigenvalues[0] <= 1e-10
            or eigenvalues[-1] / eigenvalues[0] > 1e10):
        raise MethodError('fitted_information_not_well_conditioned: ' + str(eigenvalues.tolist()))
    return dict(parameters=coefficients.reshape(2, spec.dimension), nll=value,
                attempts=attempts, specification=spec, age=data.age.copy(),
                information_min_eigenvalue=float(eigenvalues[0]),
                information_condition=float(eigenvalues[-1] / eigenvalues[0]),
                information_symmetry_error=symmetry_error)


def weighted_auc(score, case_mass, control_mass):
    """Weighted pair AUROC with exact half-credit score ties and no clipping."""
    v, w1, w0 = (np.asarray(x, dtype=float) for x in (score, case_mass, control_mass))
    if (v.ndim != 1 or w1.shape != v.shape or w0.shape != v.shape
            or not np.all(np.isfinite(np.r_[v, w1, w0]))
            or np.any(w1 < 0) or np.any(w0 < 0) or w1.sum() <= 0 or w0.sum() <= 0):
        raise MethodError('finite_scores_and_positive_case_control_mass_required')
    order = np.argsort(v, kind='stable')
    vv, a, b = v[order], w1[order], w0[order]
    starts = np.r_[0, np.flatnonzero(np.diff(vv) != 0) + 1]
    a, b = np.add.reduceat(a, starts), np.add.reduceat(b, starts)
    return float(a @ (np.cumsum(b) - .5 * b) / (a.sum() * b.sum()))


def observed_age_auc(data):
    cases = data.events[:, :, 0].sum(axis=1)
    controls = data.events[:, :, 1].sum(axis=1) + data.survivors
    return weighted_auc(data.age, cases, controls)


class EventLaw:
    """Piecewise constant coherent observed hazards at supplied covariate support.

    Zero hazards are permitted for known-law endpoint checks; fitted log hazards
    remain positive. No extrapolation beyond the supplied horizon is performed.
    """
    def __init__(self, age, mass, breaks, hazards):
        self.age = np.asarray(age, dtype=float)
        self.mass = np.asarray(mass, dtype=float)
        self.breaks = np.asarray(breaks, dtype=float)
        self.hazards = np.asarray(hazards, dtype=float)
        if (self.age.ndim != 1 or not len(self.age) or len(np.unique(self.age)) != len(self.age)
                or np.any(~np.isfinite(self.age)) or self.mass.shape != self.age.shape
                or np.any(~np.isfinite(self.mass)) or np.any(self.mass < 0) or self.mass.sum() <= 0
                or self.breaks.ndim != 1 or len(self.breaks) < 2 or self.breaks[0] != 0
                or np.any(~np.isfinite(self.breaks)) or np.any(np.diff(self.breaks) <= 0)
                or self.hazards.shape != (len(self.age), len(self.breaks) - 1, 2)
                or np.any(~np.isfinite(self.hazards)) or np.any(self.hazards < 0)):
            raise MethodError('valid_age_mixture_breaks_and_nonnegative_hazards_required')
        self.mass = self.mass / self.mass.sum()
        self.total = self.hazards.sum(axis=2)
        self.increments = self.total * np.diff(self.breaks)
        self.before = np.c_[np.zeros(len(self.age)), np.cumsum(self.increments, axis=1)[:, :-1]]
        shares = np.divide(self.hazards, self.total[:, :, None],
                           out=np.zeros_like(self.hazards), where=self.total[:, :, None] > 0)
        self.cause_incidence = np.sum(np.exp(-self.before)[:, :, None]
                                     * (-np.expm1(-self.increments))[:, :, None] * shares, axis=1)
        self.survival = np.exp(-self.increments.sum(axis=1))

    def at(self, age_index, time, theta):
        """Log S, log latent margins, conditional posterior and latent densities."""
        if not np.isfinite(theta) or theta < 0:
            raise MethodError('finite_nonnegative_theta_required')
        u = np.asarray(time, dtype=float)
        if np.any(~np.isfinite(u)) or np.any(u < 0) or np.any(u > self.breaks[-1]):
            raise MethodError('evaluation_must_be_within_supplied_horizon')
        h = self.hazards[age_index]
        widths = np.minimum(np.maximum(u[..., None] - self.breaks[:-1], 0), np.diff(self.breaks))
        inc = widths * self.total[age_index]
        log_s = -inc.sum(axis=-1)
        if theta == 0:
            log_l = -np.einsum('...k,kj->...j', widths, h)
        else:
            share = np.divide(h, self.total[age_index, :, None], out=np.zeros_like(h),
                              where=self.total[age_index, :, None] > 0)
            # For moderate cumulative hazards, expm1/log1p also retain theta -> 0.
            v = theta * inc
            if theta * float(self.increments[age_index].sum()) < 500:
                increase = np.expm1(v) * np.exp(theta * self.before[age_index])
                log_l = -np.log1p(increase @ share) / theta
            else:
                with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                    log_inc = v + np.log(-np.expm1(-v)) + theta * self.before[age_index]
                    terms = log_inc[..., :, None] + np.log(share)
                zeros = np.zeros(terms.shape[:-2] + (1, 2))
                log_l = -logsumexp(np.concatenate([zeros, terms], axis=-2), axis=-2) / theta
        k = np.minimum(np.searchsorted(self.breaks, u, side='right') - 1, len(h) - 1)
        local = h[k]
        q = np.exp((1 + theta) * (log_s - log_l[..., 0]))
        density = local * np.exp(-theta * log_s[..., None] + (1 + theta) * log_l)
        return dict(log_survival=log_s, log_margins=log_l, posterior=q, latent_density=density)

    def model_age_auc(self):
        p = self.cause_incidence[:, 0]
        return weighted_auc(self.age, self.mass * p, self.mass * (1 - p))


def fitted_law(result, data):
    spec = data.specification
    p = probabilities(result['parameters'], data.age, spec)
    # Keep only hazard-change boundaries; include the interaction boundary.
    masses = data.events.sum(axis=(1, 2)) + data.survivors
    cuts = sorted(set(spec.cuts) | ({60} if spec.late_interaction and spec.horizon >= 60 else set()))
    return EventLaw(data.age, masses, spec.edges[cuts], p['rates'][:, cuts[:-1], :])


@lru_cache(maxsize=12)
def _gauss(nodes):
    x, w = roots_legendre(nodes)
    return (x + 1) / 2, w / 2


def posterior_quadrature(law, theta, nodes=32):
    """Mixture posterior law, integrated on exact primary-margin mass per interval."""
    if not isinstance(nodes, (int, np.integer)) or nodes < 4:
        raise MethodError('at_least_four_integer_quadrature_nodes_required')
    scores, weights = [], []
    u, w = _gauss(nodes)
    for a, pi in enumerate(law.mass):
        if pi == 0:
            continue
        edge = law.at(a, law.breaks, theta)
        log_l = edge['log_margins'][:, 0]
        scores.append(np.array([0.]))
        weights.append(np.array([pi * np.exp(log_l[-1])]))
        for k, (left, right) in enumerate(zip(log_l[:-1], log_l[1:])):
            fraction = -np.expm1(right - left)
            mass = np.exp(left) * fraction
            if mass <= 0:
                continue
            log_target = left + np.log1p(-fraction * u)
            h1 = law.hazards[a, k, 0]
            if theta == 0:
                offset = -(log_target - left) / h1
            else:
                delta = -theta * (log_target - left)
                log_delta_r = -theta * left + np.log(np.expm1(delta))
                share = h1 / law.total[a, k]
                log_change = log_delta_r - np.log(share) - theta * law.before[a, k]
                offset = np.logaddexp(0., log_change) / (theta * law.total[a, k])
            if (np.min(offset) < -1e-9 or np.max(offset) > np.diff(law.breaks)[k] + 1e-9):
                raise MethodError('primary_mass_inversion_outside_interval')
            log_s = -law.before[a, k] - law.total[a, k] * offset
            q = np.exp((1 + theta) * (log_s - log_target))
            scores.append(q)
            weights.append(pi * mass * w)
    return np.concatenate(scores), np.concatenate(weights)


def posterior_auc(scores, weights):
    q, w = np.asarray(scores), np.asarray(weights)
    if (q.ndim != 1 or w.shape != q.shape or np.any(~np.isfinite(q))
            or np.any(~np.isfinite(w)) or np.any(w < 0)
            or np.any(q < -1e-12) or np.any(q > 1 + 1e-12)
            or abs(w.sum() - 1) > 1e-9):
        raise MethodError('valid_unit_mass_posterior_distribution_required')
    order = np.argsort(q, kind='stable')
    q, w = q[order], w[order]
    p = float(q @ w)
    if not 0 < p < 1:
        raise MethodError('positive_primary_and_control_probabilities_required')
    previous_w = np.cumsum(w) - w
    previous_qw = np.cumsum(w * q) - w * q
    gmd = float(2 * np.sum(w * (q * previous_w - previous_qw)))
    return dict(C=float(.5 + gmd / (4 * p * (1 - p))), p=p, mass=float(w.sum()), gmd=gmd)


def ceiling(law, theta, tolerance=1e-6, initial_nodes=16, max_nodes=1024):
    """Refine posterior quadrature; return numerical diagnostics, never a CI."""
    if not np.isfinite(theta) or theta < 0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise MethodError('nonnegative_theta_and_positive_tolerance_required')
    if (not isinstance(initial_nodes, int) or not isinstance(max_nodes, int)
            or initial_nodes < 4 or max_nodes < 2 * initial_nodes):
        raise MethodError('valid_initial_and_maximum_nodes_required')
    expected_p = float(law.mass @ law.cause_incidence[:, 0])
    previous = None
    history = []
    nodes = initial_nodes
    while nodes <= max_nodes:
        q, w = posterior_quadrature(law, theta, nodes)
        answer = posterior_auc(q, w)
        error = abs(answer['p'] - expected_p)
        change = None if previous is None else abs(answer['C'] - previous)
        history.append(dict(nodes=nodes, C=answer['C'], incidence_error=error, change=change))
        if change is not None and change <= tolerance and error <= min(1e-8, tolerance):
            model_a = law.model_age_auc()
            if answer['C'] < model_a - max(tolerance, 1e-8) or answer['C'] > 1 + 1e-9:
                raise MethodError('oracle_order_or_unit_bound_failed')
            return dict(**answer, theta=float(theta), nodes=nodes, refinement=change,
                        incidence_error=error, A_model=model_a, history=history,
                        p_model=expected_p)
        previous = answer['C']
        nodes *= 2
    raise MethodError('posterior_quadrature_not_converged: ' + str(history))


def point_surface(result, data, theta=(0., .5, 1., 2., 4.), tolerance=1e-6):
    """Joint point estimates only. No replication or confidence intervals here."""
    law = fitted_law(result, data)
    observed_a = observed_age_auc(data)
    rows = []
    for value in theta:
        c = ceiling(law, value, tolerance=tolerance)
        rows.append(dict(theta=float(value), **relative_assessment(observed_a, c['C']),
                         A_model=c['A_model'], p_model=c['p_model'],
                         nodes=c['nodes'], refinement=c['refinement']))
    return rows


def relative_assessment(observed_auc, ceiling_auc):
    """Retain negative gaps and ratios above one in finite/model-based estimates."""
    if (not np.isfinite(observed_auc) or not np.isfinite(ceiling_auc)
            or not 0 <= observed_auc <= 1 or not .5 <= ceiling_auc <= 1 + 1e-12):
        raise MethodError('valid_observed_auc_and_posterior_ceiling_required')
    return dict(A=float(observed_auc), C=float(ceiling_auc),
                D=float(ceiling_auc - observed_auc), E=float(observed_auc / ceiling_auc))
