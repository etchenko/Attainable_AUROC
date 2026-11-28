"""Exact sufficient-statistic version of the preserved grouped-event reference."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ceiling as reference

AGES = np.arange(40., 80.)


@dataclass
class Layout:
    spec: reference.Specification

    def __post_init__(self):
        cuts = set(self.spec.cuts)
        if self.spec.late_interaction:
            cuts.add(60)
        self.cuts = np.array(sorted(cuts), int)
        self.breaks = self.spec.edges[self.cuts]
        self.design = self.spec.design(AGES)[:, self.cuts[:-1], :]
        self.width_values = np.unique(np.diff(self.spec.edges))
        self.nk = len(self.cuts) - 1
        self.p = self.spec.dimension
        self.m = len(self.width_values)
        self.size = 40 * self.nk * (3 + self.m) + 40

    def pack(self, events, survivors):
        """Counts can have leading PSU/batch dimensions; final shape age,month,cause."""
        e, s = np.asarray(events), np.asarray(survivors)
        if e.shape[-3:] != (40, self.spec.horizon + 1, 2) or s.shape != e.shape[:-2]:
            raise reference.MethodError('monthly_sufficient_statistic_shape')
        total = e.sum(axis=-1)
        # Time before the event's bin, not its unknown within-bin event time.
        after = np.cumsum(total[..., ::-1], axis=-1)[..., ::-1] - total + s[..., None]
        exposure = np.empty(e.shape[:-2] + (self.nk,))
        cause = np.empty(e.shape[:-2] + (self.nk, 2))
        by_width = np.zeros(e.shape[:-2] + (self.nk, self.m))
        widths = np.diff(self.spec.edges)
        for k, (lo, hi) in enumerate(zip(self.cuts[:-1], self.cuts[1:])):
            exposure[..., k] = np.sum(after[..., lo:hi] * widths[lo:hi], axis=-1)
            cause[..., k, :] = np.sum(e[..., lo:hi, :], axis=-2)
            for j, width in enumerate(self.width_values):
                use = np.flatnonzero(widths[lo:hi] == width) + lo
                by_width[..., k, j] = np.sum(total[..., use], axis=-1)
        age_weight = s + total.sum(axis=-1)
        lead = e.shape[:-3]
        return np.concatenate([cause.reshape(lead + (-1,)), exposure.reshape(lead + (-1,)),
                               by_width.reshape(lead + (-1,)), age_weight], axis=-1)

    def unpack(self, stats):
        v = np.asarray(stats, float)
        if v.shape != (self.size,):
            raise reference.MethodError('sufficient_statistic_vector_shape')
        n = 40 * self.nk
        cause = v[:2*n].reshape(40, self.nk, 2)
        exposure = v[2*n:3*n].reshape(40, self.nk)
        counts_width = v[3*n:(3+self.m)*n].reshape(40, self.nk, self.m)
        age_weight = v[-40:]
        return cause, exposure, counts_width, age_weight

    def objective(self, b, stats, hessian=True):
        cause, exposure, counts, age_weight = self.unpack(stats)
        coefficient = np.asarray(b).reshape(2, self.p)
        eta = np.einsum('akp,jp->akj', self.design, coefficient)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            h = np.exp(eta); lam = h.sum(axis=-1)
            share = h / lam[..., None]
            z = lam[..., None] * self.width_values
            r = np.exp(-z)
            log_bin = np.log(-np.expm1(-z))
            phi = np.empty_like(z); beta = np.empty_like(z)
            small = z < 1e-4
            phi[small] = -z[small]/2 + z[small]**2/12 - z[small]**4/720
            beta[small] = -z[small]/2 + z[small]**2/6 - z[small]**4/180
            v = z[~small]; rr = r[~small]; den = -np.expm1(-v)
            phi[~small] = v*rr/den - 1
            beta[~small] = v*rr/den - v*v*rr/(den*den)
            A = np.sum(counts * phi, axis=-1)
            B = np.sum(counts * beta, axis=-1)
            nll = (np.sum(lam*exposure) - np.sum(cause*eta)
                   + np.sum(cause.sum(axis=-1)*np.log(lam)) - np.sum(counts*log_bin))
            g_eta = h*exposure[..., None] - cause - share*A[..., None]
        W = age_weight.sum()
        if W <= 0 or not np.isfinite(nll) or not np.all(np.isfinite(g_eta)):
            return np.inf, np.full(2*self.p, np.nan), None
        gradient = np.einsum('akj,akp->jp', g_eta, self.design).ravel()/W
        if not hessian:
            return float(nll/W), gradient, None
        info = np.zeros((2*self.p, 2*self.p))
        for j in range(2):
            for l in range(2):
                local = share[..., j]*share[..., l]*(A-B)
                if j == l:
                    local += h[..., j]*exposure - share[..., j]*A
                info[j*self.p:(j+1)*self.p, l*self.p:(l+1)*self.p] = np.einsum(
                    'ak,akp,akq->pq', local, self.design, self.design)/W
        return float(nll/W), gradient, info

    def fit(self, stats, initial=None):
        cause, exposure, counts, aw = self.unpack(stats)
        if np.min(cause) < -1e-7 or np.min(aw) < -1e-7 or aw.sum() <= 0:
            raise reference.MethodError('invalid_survey_sufficient_statistics')
        if np.linalg.matrix_rank(np.c_[np.ones(40), reference.age_basis(AGES)][aw > 0]) < 5:
            raise reference.MethodError('survey_age_design_rank')
        if np.any(cause.sum(axis=(0, 1)) <= 0):
            raise reference.MethodError('survey_primary_competing_support')
        for lo, hi in zip(self.spec.cuts[:-1], self.spec.cuts[1:]):
            selected = (self.cuts[:-1] >= lo) & (self.cuts[:-1] < hi)
            if np.any(cause[:, selected, :].sum(axis=(0, 1)) <= 0):
                raise reference.MethodError('survey_baseline_cause_support')
        # Integrated event probabilities identify only finite models with remaining survival.
        if aw.sum() - cause.sum() <= 0:
            raise reference.MethodError('survey_event_free_support')
        cold = np.zeros((2, self.p))
        cold[:, :self.spec.intervals] = np.log(cause.sum(axis=(0, 1))/aw.sum()
                                                     /self.breaks[-1])[:, None]
        starts = [cold.ravel()] if initial is None else [np.asarray(initial).ravel(), cold.ravel()]
        attempts = []
        for start in starts:
            b = start.copy(); trace = []; accepted = False
            for iteration in range(60):
                value, gradient, H = self.objective(b, stats)
                score = float(np.max(abs(gradient)))
                if H is None:
                    break
                eig = np.linalg.eigvalsh(H)
                trace.append([value, score, float(eig[0])])
                if score < 3e-10:
                    accepted = eig[0] > 1e-10 and eig[-1]/eig[0] < 1e10
                    break
                shift = max(0., 1e-7 - eig[0])
                step = np.linalg.solve(H + shift*np.eye(len(b)), gradient)
                descent = float(gradient @ step)
                length = 1.
                while length >= 2**-25:
                    candidate = b-length*step
                    new_value = self.objective(candidate, stats, False)[0]
                    if new_value <= value - 1e-4*length*descent + 1e-14:
                        b = candidate
                        break
                    length /= 2
                else:
                    break
            attempts.append(dict(iterations=len(trace), accepted=bool(accepted),
                                 final=trace[-1] if trace else None))
            if accepted:
                return dict(parameters=b.reshape(2, self.p), nll=float(value),
                            max_score=score, min_information=float(eig[0]),
                            condition=float(eig[-1]/eig[0]), attempts=attempts)
        raise reference.MethodError('full_survey_fit_failed: '+str(attempts))

    def law(self, parameters, stats):
        age_weight = self.unpack(stats)[3]
        h = np.exp(np.einsum('akp,jp->akj', self.design, np.asarray(parameters)))
        return reference.EventLaw(AGES, age_weight, self.breaks, h)


def fast_ceiling(law, theta, nodes=128):
    """Same posterior-mass quadrature, vectorized over ages and hazard intervals."""
    h = law.hazards; tot = law.total; da = law.increments
    if theta == 0:
        log_after = -np.cumsum(h*np.diff(law.breaks)[None, :, None], axis=1)
    else:
        change = np.expm1(theta*da)*np.exp(theta*law.before)
        share = np.divide(h, tot[..., None], out=np.zeros_like(h), where=tot[..., None] > 0)
        log_after = -np.log1p(np.cumsum(change[..., None]*share, axis=1))/theta
    before = np.concatenate([np.zeros((len(law.age), 1, 2)), log_after[:, :-1]], axis=1)
    left, right = before[..., 0], log_after[..., 0]
    fraction = -np.expm1(right-left)
    mass = np.exp(left)*fraction
    u, w = reference._gauss(nodes)
    target = left[..., None]+np.log1p(-fraction[..., None]*u)
    if theta == 0:
        offset = -(target-left[..., None])/h[..., 0, None]
    else:
        delta = -theta*(target-left[..., None])
        log_change = (-theta*left[..., None]+np.log(np.expm1(delta))
                      -np.log(h[..., 0]/tot)[..., None]-theta*law.before[..., None])
        offset = np.logaddexp(0., log_change)/(theta*tot[..., None])
    logS = -law.before[..., None]-tot[..., None]*offset
    q = np.exp((1+theta)*(logS-target))
    weights = law.mass[:, None, None]*mass[..., None]*w
    score = np.r_[np.zeros(len(law.age)), q.ravel()]
    weight = np.r_[law.mass*np.exp(log_after[:, -1, 0]), weights.ravel()]
    value = reference.posterior_auc(score, weight)
    incidence = float(law.mass @ law.cause_incidence[:, 0])
    if abs(value['p']-incidence) > 1e-8:
        raise reference.MethodError('fast_ceiling_incidence_identity')
    return value['C']


def point(layout, stats, parameters, theta=(0., .5, 1., 2., 4.), nodes=128):
    causes, _, _, age_weight = layout.unpack(stats)
    primary = causes[:, :, 0].sum(axis=1)
    A = reference.weighted_auc(AGES, primary, age_weight-primary)
    law = layout.law(parameters, stats)
    C = np.array([fast_ceiling(law, t, nodes) for t in theta])
    if np.any(C < law.model_age_auc()-1e-6) or np.any(C > 1+1e-10):
        raise reference.MethodError('fast_oracle_order')
    return np.column_stack([np.full(len(C), A), C, C-A, A/C]), law


def transform(values):
    out = np.asarray(values).copy()
    if np.any(out[..., 0] <= 0) or np.any(out[..., 0] >= 1) or np.any(out[..., 1] <= .5) or np.any(out[..., 1] >= 1):
        raise reference.MethodError('interval_transform_boundary')
    out[..., 0] = logit(out[..., 0]); out[..., 1] = logit(2*out[..., 1]-1)
    out[..., 3] = np.log(out[..., 3])
    return out


def inverse(values):
    out = np.asarray(values).copy()
    out[..., 0] = expit(out[..., 0]); out[..., 1] = (expit(out[..., 1])+1)/2
    out[..., 3] = np.exp(out[..., 3])
    return out
