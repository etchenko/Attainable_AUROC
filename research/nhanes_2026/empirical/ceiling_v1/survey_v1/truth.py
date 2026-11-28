"""Independent posterior-CDF integral for through-horizon conditional ceilings."""
import numpy as np
from scipy.integrate import quad


def cdf_ceiling(law, theta):
    n, k = law.total.shape
    logs = []; L = []
    for a in range(n):
        at = law.at(a, law.breaks, theta)
        logs.append(at['log_survival']); L.append(at['log_margins'][:, 0])
    logs, L = np.array(logs), np.array(L)
    qedge = np.exp((1+theta)*(logs-L))
    ql, qr = qedge[:, :-1].ravel(), qedge[:, 1:].ravel()
    leftL, rightL = L[:, :-1].ravel(), L[:, 1:].ravel()
    pi = np.repeat(law.mass, k)
    dm = pi*(np.exp(leftL)-np.exp(rightL))
    atom = float(law.mass @ np.exp(L[:, -1]))
    total = law.total.ravel(); h1 = law.hazards[..., 0].ravel(); h2 = law.hazards[..., 1].ravel()
    logS = logs[:, :-1].ravel()
    minimum = np.minimum(ql, qr); maximum = np.maximum(ql, qr)

    def cdf(value):
        answer = atom+dm[value >= maximum].sum()
        use = (value > minimum)&(value < maximum)&(abs(ql-qr) > 1e-14)
        if np.any(use):
            if theta == 0:
                offset = -np.log(value/ql[use])/h2[use]
                rootL = np.exp(leftL[use]-h1[use]*offset)
            else:
                p = h1[use]/total[use]
                v = value**(theta/(1+theta)); vl = ql[use]**(theta/(1+theta))
                offset = -np.log((v-p)/(vl-p))/(theta*total[use])
                rootL = np.exp(logS[use]-total[use]*offset-np.log(value)/(1+theta))
            increasing = ql[use] < qr[use]
            answer += np.sum(pi[use]*np.where(increasing,
                np.exp(leftL[use])-rootL, rootL-np.exp(rightL[use])))
        return float(answer)

    edges = np.unique(np.r_[0., qedge.ravel(), 1.])
    gmd = 0.; estimated_error = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi-lo < 1e-14: continue
        value, error = quad(lambda z: 2*cdf(z)*(1-cdf(z)), lo, hi, epsabs=1e-13,
                            epsrel=1e-9, limit=100)
        gmd += value; estimated_error += error
    incidence = float(law.mass @ law.cause_incidence[:, 0])
    return dict(C=.5+gmd/(4*incidence*(1-incidence)), integral_error=estimated_error)
