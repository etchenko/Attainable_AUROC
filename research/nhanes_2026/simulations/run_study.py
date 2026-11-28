"""Versioned ADEMP study. Run from the workspace root; Python >=3.10.

Phases: truth, pilot, freeze, main, report (see README.md).
Historical research modules/results are never modified or imported for scoring.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid, quad
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.special import expit, ndtr, roots_legendre

ROOT = Path(__file__).resolve().parent
VERSION = "v1"
OUT = ROOT / "outputs" / VERSION
GRID = dict(nz=2001, nx=8193, xlow=-35., xhigh=6., normal_tail=10.)
SEED = 2026101507


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def auc(score, outcome):
    score = np.asarray(score, float)
    outcome = np.asarray(outcome, bool)
    if not outcome.any() or outcome.all() or np.any(~np.isfinite(score)):
        raise ValueError("Finite scores and both outcomes required")
    controls = np.sort(score[~outcome])
    cases = score[outcome]
    v = (np.searchsorted(controls, cases, side="left") +
         np.searchsorted(controls, cases, side="right")) / (2 * len(controls))
    return float(v.mean())


def auc_and_se(score, outcome):
    """Two-sample U-statistic SE; the scores must be externally specified."""
    score = np.asarray(score, float)
    outcome = np.asarray(outcome, bool)
    a = np.sort(score[outcome]); b = np.sort(score[~outcome])
    if len(a) < 2 or len(b) < 2:
        raise ValueError("At least two cases and controls required for AUC SE")
    va = (np.searchsorted(b, a, side="left") +
          np.searchsorted(b, a, side="right")) / (2 * len(b))
    vb = 1 - (np.searchsorted(a, b, side="left") +
              np.searchsorted(a, b, side="right")) / (2 * len(a))
    estimate = float(va.mean())
    se = float(np.sqrt(va.var(ddof=1)/len(a)+vb.var(ddof=1)/len(b)))
    return estimate, se


def weighted_posterior_auc(scores, mass):
    scores = np.asarray(scores).ravel(); mass = np.asarray(mass).ravel()
    order = np.argsort(scores, kind="stable")
    scores, mass = scores[order], mass[order]
    mu = float(np.dot(scores, mass))
    below_m = np.cumsum(mass)-mass
    below_y = np.cumsum(mass*scores)-mass*scores
    distance = 2*np.sum(mass*(scores*below_m-below_y))
    return float(.5+distance/(4*mu*(1-mu))), mu


def law(name, shape1=1., scale1=1., shape2=1., scale2=1., theta=0., horizon=1.):
    return dict(name=name, shape1=shape1, scale1=scale1,
                shape2=shape2, scale2=scale2, theta=theta, horizon=horizon)


LAWS = [law("unit_exponential"),
        law("lower_competing_incidence", scale2=4.),
        law("higher_competing_incidence", scale2=.25),
        law("weibull_shapes", shape1=1.4, shape2=2., scale2=.8),
        law("clayton_equal", theta=1.),
        law("clayton_nonoptimal", scale1=.25, theta=1.)]


def primary_nodes(params, n=1200, kind=1):
    if params.get("family") == "fixed_observed_constant_hazards":
        theta=params["theta"];share=params[f"share{kind}"];rate=params["observed_total_rate"]
        lim=(share*rate*params["horizon"] if theta==0 else
             np.log1p(share*np.expm1(theta*rate*params["horizon"]))/theta)
        z,w=roots_legendre(n);x=(z+1)*lim/2
        s=(x/(share*rate) if theta==0 else np.log1p(np.expm1(theta*x)/share)/(theta*rate))
        return s,w*lim/2*np.exp(-x),np.exp(-lim)
    k, scale = params[f"shape{kind}"], params[f"scale{kind}"]
    lim = (params["horizon"]/scale)**k
    z, w = roots_legendre(n)
    x = (z+1)*lim/2
    return scale*x**(1/k), w*lim/2*np.exp(-x), np.exp(-lim)


def diagonal_q(s, p, kind=1):
    if p.get("family") == "fixed_observed_constant_hazards":
        th=p["theta"];share=p[f"share{kind}"];rate=p["observed_total_rate"]
        h=share*rate*s if th==0 else np.log1p(share*np.expm1(th*rate*s))/th
        return np.exp((th+1)*(h-rate*s))
    h1 = (s/p["scale1"])**p["shape1"]
    h2 = (s/p["scale2"])**p["shape2"]
    th = p["theta"]
    if th == 0:
        return np.exp(-h2 if kind == 1 else -h1)
    # Log-sum-exp avoids overflow in strong-dependence/tail stress settings.
    mx = np.maximum(th*h1, th*h2)
    logs = -(mx+np.log(np.exp(th*h1-mx)+np.exp(th*h2-mx)-np.exp(-mx)))/th
    return np.exp((th+1)*(logs+(h1 if kind == 1 else h2)))


def primary_truth(p, n=2000):
    s, w, tail = primary_nodes(p, n)
    q = diagonal_q(s, p)
    c, mu = weighted_posterior_auc(np.r_[0., q], np.r_[tail, w])
    if p.get("family") == "fixed_observed_constant_hazards":
        th=p["theta"];rate=p["observed_total_rate"];share=p["share1"]
        marginal_s1=np.exp(-share*rate*s) if th==0 else np.exp(-np.log1p(share*np.expm1(th*rate*s))/th)
    else:
        marginal_s1 = np.exp(-(s/p["scale1"])**p["shape1"])
    b = float((np.dot(marginal_s1, w*q)-mu*mu/2)/(mu*(1-mu)))
    s2, w2, _ = primary_nodes(p, n, kind=2)
    f2 = float(np.dot(w2, diagonal_q(s2, p, kind=2)))
    if p.get("family") == "fixed_observed_constant_hazards":
        surv=float(np.exp(-p["observed_total_rate"]*p["horizon"]))
    else:
        ht1 = (p["horizon"]/p["scale1"])**p["shape1"]
        ht2 = (p["horizon"]/p["scale2"])**p["shape2"]
        theta = p["theta"]
        surv = float(np.exp(-ht1-ht2) if theta == 0 else
                     (np.exp(theta*ht1)+np.exp(theta*ht2)-1)**(-1/theta))
    return dict(B=b, C0=c, F1=mu, F2=f2, S=surv,
                incidence_sum_error=abs(mu+f2+surv-1), nodes=n)


def draw_times(rng, n, p):
    theta = p["theta"]
    if theta == 0:
        h1, h2 = rng.exponential(size=(2, n))
    else:
        frailty = rng.gamma(1/theta, 1., n)
        h1 = np.log1p(rng.exponential(size=n)/frailty)/theta
        h2 = np.log1p(rng.exponential(size=n)/frailty)/theta
    if p.get("family") == "fixed_observed_constant_hazards":
        rate=p["observed_total_rate"]
        if theta==0:return h1/(p["share1"]*rate),h2/(p["share2"]*rate)
        return (np.log1p(np.expm1(theta*h1)/p["share1"])/(theta*rate),
                np.log1p(np.expm1(theta*h2)/p["share2"])/(theta*rate))
    return (p["scale1"]*h1**(1/p["shape1"]),
            p["scale2"]*h2**(1/p["shape2"]))


def gamma_tau(tau):
    return float(2*quad(lambda d: ndtr(d/(tau*np.sqrt(2)))*expit(d)*expit(-d),
                        0, np.inf, epsabs=1e-12)[0])


def tau_from_gamma(gamma):
    return brentq(lambda v: gamma_tau(v)-gamma, 1e-6, 200.)


def direct_gaussian(a, z, tau):
    """Independent adaptive integral, not the posterior-table algorithm."""
    mode = brentq(lambda x: 1-np.exp(x)-(z+x)/tau**2, -max(100., abs(z)+20*tau), 10.)
    peak = mode-np.exp(mode)-(z+mode)**2/(2*tau*tau)
    def f(x):
        return np.exp(x-np.exp(min(x, 700.))-(z+x)**2/(2*tau*tau)-peak)
    low = min(-80., mode-20*tau)
    high = max(8., mode+20*tau)
    den = quad(f, low, mode, epsabs=1e-12)[0]+quad(f, mode, high, epsabs=1e-12)[0]
    if a <= low: return 1.
    if a >= high: return 0.
    num = (quad(f, a, mode, epsabs=1e-12)[0]+quad(f, mode, high, epsabs=1e-12)[0]
           if a < mode else quad(f, a, high, epsabs=1e-12)[0])
    return float(num/den)


class GaussianGrid:
    """Deterministic prior/likelihood grid, independent of every replication."""
    def __init__(self, gamma, config=None):
        self.gamma = gamma
        self.tau = tau_from_gamma(gamma)
        self.config = dict(GRID if config is None else config)
        self.xx = np.linspace(self.config["xlow"], self.config["xhigh"], self.config["nx"])
        self.zz = np.linspace(-self.config["xhigh"]-self.config["normal_tail"]*self.tau,
                              -self.config["xlow"]+self.config["normal_tail"]*self.tau,
                              self.config["nz"])
        table = np.empty((len(self.zz), len(self.xx)), dtype=np.float32)
        self.density = np.zeros(len(self.zz))
        for start in range(0, len(self.zz), 32):
            z = self.zz[start:start+32, None]
            ll = self.xx-np.exp(self.xx)-(z+self.xx)**2/(2*self.tau*self.tau)
            peak = ll.max(axis=1, keepdims=True)
            density = np.exp(ll-peak)
            tail = -cumulative_trapezoid(density[:, ::-1], self.xx[::-1], axis=1,
                                         initial=0)[:, ::-1]
            self.density[start:start+32] = tail[:, 0]*np.exp(peak[:, 0])/(self.tau*np.sqrt(2*np.pi))
            table[start:start+32] = tail/tail[:, 0, None]
        self.interp = RegularGridInterpolator((self.zz, self.xx), table, bounds_error=True)
        self.zmass = self.density*np.r_[.5, np.ones(len(self.zz)-2), .5]*(self.zz[1]-self.zz[0])
        self.integration_mass_error = float(abs(self.zmass.sum()-1))
        if self.integration_mass_error > 1e-8:
            raise ArithmeticError("Gaussian signal integration mass error")

    def posterior(self, threshold, z):
        threshold, z = np.broadcast_arrays(np.asarray(threshold), np.asarray(z))
        a = threshold.ravel(); zz = z.ravel()
        answer = np.empty(len(a))
        low = a <= self.xx[0]; high = a >= self.xx[-1]
        inside = (~low)&(~high)&(zz >= self.zz[0])&(zz <= self.zz[-1])
        answer[low] = 1.; answer[high] = 0.
        answer[inside] = self.interp(np.column_stack([zz[inside], a[inside]]))
        outside = (~low)&(~high)&(~inside)
        for j in np.flatnonzero(outside):
            answer[j] = direct_gaussian(a[j], zz[j], self.tau)
        return answer.reshape(threshold.shape), int(outside.sum())

    def truth(self, p, n=600):
        if p["theta"] != 0:
            raise ValueError("This Gaussian posterior requires independent latent risks")
        s, w, tail = primary_nodes(p, n)
        a = p["shape2"]*np.log(s/p["scale2"])
        score, out = self.posterior(a[:, None], self.zz[None, :])
        mass = w[:, None]*self.zmass[None, :]
        value, mu = weighted_posterior_auc(np.r_[0., score.ravel()], np.r_[tail, mass.ravel()])
        return dict(C=value, mu=mu, signal_mass_error=self.integration_mass_error,
                    primary_nodes=n, out_of_grid=out)


def mixture_truth(p, gamma, n=2000):
    if p["theta"] != 0:
        raise ValueError("This mixture posterior requires independent latent risks")
    reliability = np.sqrt(6*gamma-2)-1
    s, w, tail = primary_nodes(p, n)
    q = diagonal_q(s, p)
    scores = np.r_[0., (1-reliability)*q, reliability+(1-reliability)*q]
    mass = np.r_[tail, w*(1-q), w*q]
    ceiling, mu = weighted_posterior_auc(scores, mass)
    return dict(C=ceiling, mu=mu, p=float(reliability), gamma=gamma, nodes=n)


def signal_scores(rng, t1, t2, p, grids):
    eligible = t1 <= p["horizon"]
    y = eligible & (t1 < t2)
    q = diagonal_q(t1, p)
    scores = {"ranking_B": -t1, "posterior_C0": eligible*q,
              "primary_noisy_0.5": -np.log(t1)+.5*rng.normal(size=len(t1)),
              "primary_noisy_1.5": -np.log(t1)+1.5*rng.normal(size=len(t1)),
              "exact_information": y.astype(float)}
    diagnostics = {}
    if p["theta"] == 0:
        replacement = p["scale2"]*rng.weibull(p["shape2"], len(t1))
        branch = rng.random(len(t1)); noise = rng.normal(size=len(t1))
        for gamma, grid in grids.items():
            key = f"{gamma:.2f}"
            reliability = np.sqrt(6*gamma-2)-1
            u = np.where(branch < reliability, t2, replacement)
            mix = eligible*(reliability*(u > t1)+(1-reliability)*q)
            z = -p["shape2"]*np.log(t2/p["scale2"])+grid.tau*noise
            gauss = np.zeros(len(t1))
            gauss[eligible], outside = grid.posterior(p["shape2"]*np.log(t1[eligible]/p["scale2"]), z[eligible])
            scores[f"copy_replace_{key}"] = mix
            scores[f"gaussian_{key}"] = gauss
            # Outcome-independent noise conditional on the admitted features.
            scores[f"partial_marker_{key}"] = gauss+.05*rng.normal(size=len(t1))
            pairs = np.arange(0, len(t1)-1, 2); other = pairs+1
            diagnostics[f"gaussian_concordance_{key}"] = float(np.mean((z[pairs] > z[other]) == (t2[pairs] < t2[other])))
            diagnostics[f"copy_concordance_{key}"] = float(np.mean((u[pairs] < u[other]) == (t2[pairs] < t2[other])))
            diagnostics[f"posterior_residual_{key}"] = float((y-gauss).mean())
            diagnostics[f"out_of_grid_{key}"] = outside
    return scores, y, diagnostics


def calibration_laws():
    path = ROOT.parent / "outputs" / "nhanes_calibration.json"
    if not path.exists(): return []
    cal = json.loads(path.read_text())
    # The calibration schema is deliberately explicit; no silent endpoint mapping.
    f1, f2 = cal["primary_incidence"], cal["competing_incidence"]
    total = f1+f2
    if not 0 < total < 1: raise ValueError("Calibration incidences must sum to (0,1)")
    h = cal["horizon_years"]
    rate = -np.log1p(-total)/h
    result=[]
    for theta in [0.,1.]:
        p=law(f"nhanes_same_observed_theta{int(theta)}",scale1=1/(rate*f1/total),
              scale2=1/(rate*f2/total),horizon=h,theta=theta)
        p.update(family="fixed_observed_constant_hazards",share1=f1/total,share2=f2/total,
                 observed_total_rate=rate,calibration_source_hash=hash_file(path),
                 calibration_features="marginal ten-year incidence; age-sex distribution sampled independently of event times",
                 calibration_uncertainty="excluded; condition on fixed public weighted calibration features")
        result.append(p)
    return result


def truth_phase():
    OUT.mkdir(parents=True, exist_ok=True)
    grids = {v: GaussianGrid(v) for v in [.6, .8]}
    coarse = {v: GaussianGrid(v, dict(GRID, nz=1001, nx=4097)) for v in [.6, .8]}
    result = dict(version=VERSION, seed=SEED, created_utc=datetime.now(timezone.utc).isoformat(),
                  grid=GRID, laws=[], independent_truth_checks=[])
    laws = LAWS+calibration_laws()
    for i, p in enumerate(laws):
        fine = primary_truth(p)
        small = primary_truth(p, 1000)
        row = dict(law=p, primary=fine, primary_refinement={k:abs(fine[k]-small[k]) for k in ["B", "C0", "F1", "F2"]}, signals=[])
        for gamma, grid in grids.items():
            if p["theta"] != 0: continue
            m = mixture_truth(p, gamma); mc = mixture_truth(p, gamma, 1000)
            g = grid.truth(p); gc = coarse[gamma].truth(p, 300)
            row["signals"].append(dict(gamma=gamma, mixture=m, gaussian=g,
                mixture_refinement=abs(m["C"]-mc["C"]), gaussian_refinement=abs(g["C"]-gc["C"]),
                gaussian_effective_noise=grid.tau,
                gaussian_sigma=grid.tau/p["shape2"]))
        # An independent direct case/control rank calculation uses fresh subjects.
        # Each batch is independent; this check is not used to select main seeds.
        records = []
        for j in range(12):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 100, i, j]))
            t1, t2 = draw_times(rng, 20000, p)
            scores, y, diag = signal_scores(rng, t1, t2, p, grids)
            records.append({key:auc(v, y) for key,v in scores.items()})
        checks = {}
        for key in records[0]:
            values = np.array([v[key] for v in records])
            checks[key] = dict(mean=float(values.mean()), mcse=float(values.std(ddof=1)/np.sqrt(len(values))))
        row["independent_rank_checks"] = checks
        row["rank_check_replications"] = records
        targets = {"ranking_B":fine["B"], "posterior_C0":fine["C0"], "exact_information":1.}
        for sig in row["signals"]:
            key=f"{sig['gamma']:.2f}"
            targets[f"copy_replace_{key}"] = sig["mixture"]["C"]
            targets[f"gaussian_{key}"] = sig["gaussian"]["C"]
        row["truth_check_max_z"] = max(abs(checks[key]["mean"]-target)/(checks[key]["mcse"]+1e-15) for key,target in targets.items())
        if row["truth_check_max_z"] > 6:
            raise ArithmeticError(f"Independent rank validation failed: {p['name']}")
        if max(row["primary_refinement"].values()) > 2e-6 or fine["incidence_sum_error"] > 2e-7:
            raise ArithmeticError(f"Primary truth refinement failed: {p['name']}")
        result["laws"].append(row)
        print(p["name"], "B", round(fine["B"],6), "C0", round(fine["C0"],6), "rank-check max z", round(row["truth_check_max_z"],2), flush=True)
        write_json(OUT / "truth.json", result)
    # Adaptive integration at fixed non-data-dependent points, each grid separately.
    for gamma, grid in grids.items():
        checks=[]
        for a in [-5., -2., 0., 1.]:
            for z in [-5., 0., 3., 8.]:
                approx, _ = grid.posterior(np.array([a]), np.array([z]))
                checks.append(dict(threshold=a, signal=z, table=float(approx[0]),
                                   adaptive=direct_gaussian(a,z,grid.tau)))
        max_error=max(abs(v["table"]-v["adaptive"]) for v in checks)
        if max_error > .0005: raise ArithmeticError("Posterior adaptive check failed")
        result["independent_truth_checks"].append(dict(gamma=gamma, checks=checks, max_error=max_error,
                                                       signal_mass_error=grid.integration_mass_error))
    write_json(OUT / "truth.json", result)


def load_estimator():
    module_path = ROOT.parent / "methods" / "grouped_clayton.py"
    if not module_path.exists(): raise RuntimeError("Repaired estimator module is not yet present")
    spec = importlib.util.spec_from_file_location("new_grouped_clayton", module_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def observed_sample(rng, t1, t2, p, censoring):
    event = np.minimum(t1,t2)
    if censoring == "none": censor = np.full(len(t1), np.inf)
    elif censoring == "independent_0.7": censor = rng.exponential(p["horizon"]/.7, len(t1))
    elif censoring == "independent_2.0": censor = rng.exponential(p["horizon"]/2., len(t1))
    elif censoring == "informative_T1":
        # Individuals with earlier latent primary times have more censoring.
        population_median=p["scale1"]*np.log(2)**(1/p["shape1"])
        rate = np.where(t1 < population_median, 3., .15)/p["horizon"]
        censor = rng.exponential(1/rate)
    else: raise ValueError(censoring)
    time_obs = np.minimum(np.minimum(event,censor),p["horizon"])
    cause = np.where((event <= censor)&(event <= p["horizon"]), np.where(t1<t2,1,2), 0)
    fraction = float(np.mean((censor < event)&(censor < p["horizon"])))
    return time_obs, cause, fraction


def estimator_scenarios():
    base = LAWS[0]
    scenarios=[dict(name="exp_n500_no_censor", law=base, n=500, censor="none", fit_theta=0., inference=True),
            dict(name="exp_n500_censor", law=base, n=500, censor="independent_0.7", fit_theta=0., inference=True),
            dict(name="exp_n2000_censor", law=base, n=2000, censor="independent_0.7", fit_theta=0., inference=False),
            dict(name="exp_heavy_censor", law=base, n=500, censor="independent_2.0", fit_theta=0., inference=False),
            dict(name="weibull_censor", law=LAWS[3], n=500, censor="independent_0.7", fit_theta=0., inference=False),
            dict(name="clayton_correct", law=LAWS[4], n=500, censor="independent_0.7", fit_theta=1., inference=True),
            dict(name="clayton_assume_independent", law=LAWS[4], n=500, censor="independent_0.7", fit_theta=0., inference=False),
            dict(name="nonoptimal_ranking", law=LAWS[5], n=2000, censor="none", fit_theta=1., inference=False),
            dict(name="informative_censor_stress", law=base, n=500, censor="informative_T1", fit_theta=0., inference=False)]
    for p in calibration_laws():
        scenarios.append(dict(name=p["name"]+"_n2000",law=p,n=2000,censor="none",fit_theta=p["theta"],inference=False))
    return scenarios


def fit_one(module, times, causes, horizon, theta, nodes):
    observed = module.observed_distribution(times, causes, horizon)
    return module.reconstruct(observed, theta, nodes=nodes)


def estimator_rep(module, scenario, rep, bcount, nodes=8, phase=200):
    seed_seq = np.random.SeedSequence([SEED, phase, scenario["index"], rep])
    rng = np.random.default_rng(seed_seq)
    p=scenario["law"]; start=time.perf_counter()
    t1,t2=draw_times(rng,scenario["n"],p)
    times,causes,censored=observed_sample(rng,t1,t2,p,scenario["censor"])
    record=dict(scenario=scenario["name"], replication=rep, seed_entropy=[SEED,phase,scenario["index"],rep],
                n=scenario["n"], censor_fraction=censored, fit_theta=scenario["fit_theta"],
                fit_status="failure", bootstrap_requested=bcount, bootstrap_failures=0,
                bootstrap_errors={}, bootstrap_records=[])
    try:
        fitted=fit_one(module,times,causes,p["horizon"],scenario["fit_theta"],nodes)
        for key in ["ranking_auc","oracle_auc"]: record[key]=float(fitted[key])
        record["quadrature_nodes"]=int(fitted["quadrature_nodes"])
        record["quadrature_change"]=float(fitted["quadrature_change"])
        record["compatibility_error"]=float(fitted["compatibility_error"])
        record["fit_status"]="success"
    except Exception as exc:
        record["fit_error"]=str(exc);record["seconds"]=time.perf_counter()-start
        return record
    values=[]
    for b in range(bcount):
        index=rng.integers(0,len(times),len(times))
        try:
            f=fit_one(module,times[index],causes[index],p["horizon"],scenario["fit_theta"],nodes)
            v=[float(f["ranking_auc"]),float(f["oracle_auc"])];values.append(v)
            record["bootstrap_records"].append(dict(replication=b,status="success",B=v[0],C0=v[1]))
        except Exception as exc:
            msg=str(exc);record["bootstrap_failures"]+=1
            record["bootstrap_errors"][msg]=record["bootstrap_errors"].get(msg,0)+1
            record["bootstrap_records"].append(dict(replication=b,status="failure",reason=msg))
    record["interval_eligible"]=bool(bcount and not record["bootstrap_failures"])
    if record["interval_eligible"]:
        v=np.asarray(values)
        for j,key in enumerate(["B","C0"]):
            interval=np.quantile(v[:,j],[.025,.975])
            record[key+"_se"]=float(v[:,j].std(ddof=1))
            record[key+"_low"]=float(interval[0]);record[key+"_high"]=float(interval[1])
    record["seconds"]=time.perf_counter()-start
    return record


def pilot_phase():
    module=load_estimator();rows=[]
    for i,s in enumerate(estimator_scenarios()):
        s=dict(s,index=i)
        for rep in range(3):
            rows.append(estimator_rep(module,s,rep,19 if s["inference"] else 0,nodes=8,phase=150))
        print(s["name"], round(np.mean([r["seconds"] for r in rows[-3:]]),3),"seconds/rep", flush=True)
    result=dict(version=VERSION,phase="debugging and runtime pilot; excluded from main",replications=rows,
                module_hash=hash_file(ROOT.parent/"methods"/"grouped_clayton.py"))
    # Quadrature pilot compares identical fitted observed laws at 8,16,32 nodes.
    rng=np.random.default_rng(SEED+912);ref=[]
    for i,p in enumerate([LAWS[0],LAWS[4],LAWS[5]]):
        t1,t2=draw_times(rng,500,p);tt,cc,_=observed_sample(rng,t1,t2,p,"independent_0.7")
        fs=[fit_one(module,tt,cc,p["horizon"],p["theta"],k) for k in [8,16,32]]
        ref.append(dict(law=p["name"],B=[float(f["ranking_auc"]) for f in fs],C0=[float(f["oracle_auc"]) for f in fs]))
    result["quadrature_refinement"]=ref
    write_json(OUT/"pilot.json",result)


def freeze_phase():
    target=ROOT/"MAIN_CONFIG_v1.json"
    if target.exists(): raise RuntimeError("Main configuration already frozen")
    truth=json.loads((OUT/"truth.json").read_text());pilot=json.loads((OUT/"pilot.json").read_text())
    scenarios=[]
    for i,s in enumerate(estimator_scenarios()):
        scenarios.append(dict(s,index=i,replications=800,bootstrap_replicates=199 if s["inference"] else 0))
    # Independent pseudo-target under misspecified independence for the symmetric
    # Clayton generating law: fitted L1=sqrt(S), not the generating exp(-s).
    survival=lambda v:1/(2*np.exp(v)-1)
    primary_density=lambda v:np.exp(v)/(2*np.exp(v)-1)**2
    mu=(1-survival(1))/2
    numerator=quad(lambda v:np.sqrt(survival(v))*primary_density(v),0,1,epsabs=1e-12)[0]-mu*mu/2
    pseudo=numerator/(mu*(1-mu))
    for s in scenarios:
        if s["name"]=="clayton_assume_independent":
            s["fitted_model_pseudo_targets"]={"B":pseudo,"C0":pseudo,
                "calculation":"Independent quadrature of L1fit=sqrt(S), S=(2exp(s)-1)^-1; fitted independence with same observed law"}
    expected=0.
    for s in scenarios:
        sample=[r["seconds"] for r in pilot["replications"] if r["scenario"]==s["name"]]
        multiplier=(s["bootstrap_replicates"]+1)/(20 if s["inference"] else 1)
        expected+=float(np.mean(sample))*s["replications"]*multiplier
    config=dict(version=VERSION, frozen_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,grid=GRID,
                protocol_hash=hash_file(ROOT/"ADEMP_PROTOCOL.md"), code_hash=hash_file(__file__),
                estimator_hash=hash_file(ROOT.parent/"methods"/"grouped_clayton.py"),truth_hash=hash_file(OUT/"truth.json"),
                estimator_scenarios=scenarios,oracle_laws=[r["law"] for r in truth["laws"]],
                oracle_replications=800,oracle_n=4000,estimator_nodes=8,
                expected_estimator_runtime_seconds=expected,
                anticipated_coverage_mcse_at_95=float(np.sqrt(.95*.05/800)),
                rationale="800 estimator repetitions give coverage MCSE .0077 at .95; 800 oracle repetitions of 4000 subjects target AUC-mean MCSE <=.0005. Pilot supports 199 bootstrap resamples in three baseline settings; percentile resolution and exploratory inference scope are disclosed.",
                versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    write_json(target,config);print("Frozen; expected estimator runtime",round(expected/60,1),"minutes",flush=True)


def main_phase(allow_existing=False):
    config=json.loads((ROOT/"MAIN_CONFIG_v1.json").read_text())
    if config["estimator_hash"]!=hash_file(ROOT.parent/"methods"/"grouped_clayton.py"):
        raise RuntimeError("Estimator changed after freeze; create a new version or document an amendment")
    # Resume means completed replication records are skipped without changing seeds.
    module=load_estimator();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"estimator_replications.jsonl"
    done=set()
    if path.exists():
        if not allow_existing: raise RuntimeError("Existing main output; use --resume to continue incomplete run")
        for line in path.read_text().splitlines():
            r=json.loads(line);done.add((r["scenario"],r["replication"]))
    with path.open("a") as out:
        for s in config["estimator_scenarios"]:
            for rep in range(s["replications"]):
                if (s["name"],rep) in done: continue
                r=estimator_rep(module,s,rep,s["bootstrap_replicates"],config["estimator_nodes"])
                out.write(json.dumps(r,allow_nan=False)+"\n");out.flush()
                if rep%40==0: print(s["name"],rep,"of",s["replications"],flush=True)
    grids={v:GaussianGrid(v) for v in [.6,.8]}
    path=OUT/"oracle_replications.jsonl";done=set()
    if path.exists():
        if not allow_existing: raise RuntimeError("Existing oracle output; use --resume")
        for line in path.read_text().splitlines():
            r=json.loads(line);done.add((r["law"],r["replication"]))
    with path.open("a") as out:
        for i,p in enumerate(config["oracle_laws"]):
            for rep in range(config["oracle_replications"]):
                if (p["name"],rep) in done: continue
                seed=[SEED,300,i,rep];rng=np.random.default_rng(np.random.SeedSequence(seed));start=time.perf_counter()
                t1,t2=draw_times(rng,config["oracle_n"],p)
                scores,y,diag=signal_scores(rng,t1,t2,p,grids)
                if p.get("family") == "fixed_observed_constant_hazards":
                    calibration=json.loads((ROOT.parent/"outputs"/"nhanes_calibration.json").read_text())
                    cells=calibration["age_sex_cells"]
                    probabilities=np.array([c["probability"] for c in cells]);probabilities/=probabilities.sum()
                    picked=rng.choice(len(cells),len(t1),p=probabilities)
                    ages=np.array([c["age"] for c in cells])[picked]
                    sexes=np.array([c["sex"] for c in cells])[picked]
                    diag.update(calibrated_mean_age=float(ages.mean()),calibrated_female_fraction=float(np.mean(sexes==2)),
                                covariates_admitted_to_oracle=False,
                                competing_fraction=float(np.mean((t2<=p["horizon"])&(t2<t1))))
                vals={}
                for key,score in scores.items():
                    estimate,se=auc_and_se(score,y);vals[key]=dict(estimate=estimate,se=se)
                r=dict(law=p["name"],replication=rep,seed_entropy=seed,n=config["oracle_n"],
                       primary_fraction=float(y.mean()),scores=vals,diagnostics=diag,seconds=time.perf_counter()-start)
                out.write(json.dumps(r,allow_nan=False)+"\n");out.flush()
            print("oracle",p["name"],"done",flush=True)


def describe(values):
    a=np.asarray(values,float);n=len(a)
    if not n: return None
    sd=float(a.std(ddof=1)) if n>1 else 0.
    return dict(n=n,mean=float(a.mean()),sd=sd,mean_mcse=sd/np.sqrt(n))


def performance(records,key,truth,interval_key=None):
    good=[r for r in records if r.get("fit_status")=="success"]
    a=np.array([r[key] for r in good]);error=a-truth;n=len(records)
    s=describe(a)
    if s is None: return dict(requested=n,successes=0)
    squared=error*error
    result=dict(requested=n,successes=len(a),failure_rate=1-len(a)/n,
                truth=truth,mean=s["mean"],bias=float(error.mean()),bias_mcse=s["mean_mcse"],
                empirical_sd=s["sd"],sd_mcse=s["sd"]/np.sqrt(2*(len(a)-1)),
                rmse=float(np.sqrt(squared.mean())),
                rmse_mcse=float(squared.std(ddof=1)/np.sqrt(len(a))/(2*np.sqrt(squared.mean()))) if squared.mean()>0 else 0.,
                mean_seconds=float(np.mean([r["seconds"] for r in records])))
    result["failure_rate_mcse"]=float(np.sqrt(result["failure_rate"]*(1-result["failure_rate"])/n))
    if interval_key:
        interval=[r for r in good if r.get("interval_eligible")]
        result["interval_eligible"]=len(interval)
        if interval:
            cover=np.array([r[interval_key+"_low"]<=truth<=r[interval_key+"_high"] for r in interval])
            p=float(cover.mean());allp=float(cover.sum()/n)
            ses=[r[interval_key+"_se"] for r in interval]
            widths=[r[interval_key+"_high"]-r[interval_key+"_low"] for r in interval]
            result.update(mean_estimated_se=float(np.mean(ses)),mean_se_mcse=float(np.std(ses,ddof=1)/np.sqrt(len(ses))),
                          mean_interval_width=float(np.mean(widths)),width_mcse=float(np.std(widths,ddof=1)/np.sqrt(len(widths))),
                          coverage_among_eligible=p,coverage_mcse=float(np.sqrt(p*(1-p)/len(interval))),
                          successful_coverage_all_requested=allp,coverage_all_mcse=float(np.sqrt(allp*(1-allp)/n)))
    return result


def export_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def report_phase():
    config=json.loads((ROOT/"MAIN_CONFIG_v1.json").read_text());truth=json.loads((OUT/"truth.json").read_text())
    bylaw={r["law"]["name"]:r for r in truth["laws"]}
    reps=[json.loads(v) for v in (OUT/"estimator_replications.jsonl").read_text().splitlines()]
    oracles=[json.loads(v) for v in (OUT/"oracle_replications.jsonl").read_text().splitlines()]
    summary=[]
    for s in config["estimator_scenarios"]:
        rows=[r for r in reps if r["scenario"]==s["name"]]
        for key, estimand, intkey in [("ranking_auc","B","B"),("oracle_auc","C0","C0")]:
            perf=performance(rows,key,bylaw[s["law"]["name"]]["primary"][estimand],intkey if s["inference"] else None)
            summary.append(dict(scenario=s["name"],estimand=estimand,**perf,
                                mean_censor_fraction=float(np.mean([r["censor_fraction"] for r in rows])),
                                bootstrap_failures=sum(r["bootstrap_failures"] for r in rows)))
            if s.get("fitted_model_pseudo_targets"):
                target=s["fitted_model_pseudo_targets"][estimand]
                vals=[r[key] for r in rows if r["fit_status"]=="success"]
                summary[-1].update(fitted_model_pseudo_target=target,
                                   bias_relative_to_pseudo_target=float(np.mean(vals)-target))
    export_csv(OUT/"estimator_performance.csv",summary)
    oracle_summary=[];differences=[]
    for lawrow in truth["laws"]:
        name=lawrow["law"]["name"];rows=[r for r in oracles if r["law"]==name]
        targets={"ranking_B":lawrow["primary"]["B"],"posterior_C0":lawrow["primary"]["C0"],"exact_information":1.}
        for sig in lawrow["signals"]:
            g=f"{sig['gamma']:.2f}";targets[f"copy_replace_{g}"]=sig["mixture"]["C"];targets[f"gaussian_{g}"]=sig["gaussian"]["C"]
        for key in rows[0]["scores"]:
            val=[r["scores"][key]["estimate"] for r in rows]
            se=[r["scores"][key]["se"] for r in rows]
            desc=describe(val)
            item=dict(law=name,score=key,**desc,mean_estimated_se=float(np.mean(se)))
            if key in targets:
                target=targets[key];a=np.asarray(val);err=a-target
                covered=[v-1.96*s<=target<=v+1.96*s for v,s in zip(val,se)]
                cp=float(np.mean(covered))
                item.update(truth=target,bias=float(err.mean()),rmse=float(np.sqrt(np.mean(err*err))),
                            wald_coverage=cp,coverage_mcse=float(np.sqrt(cp*(1-cp)/len(rows))),
                            mean_interval_width=float(3.92*np.mean(se)))
            else:
                item["truth_status"]="No independent high-precision marker truth; mean AUC and Monte Carlo precision only"
            oracle_summary.append(item)
        for gamma in [.6,.8]:
            key=f"{gamma:.2f}"
            if f"gaussian_{key}" not in rows[0]["scores"]: continue
            delta=[r["scores"][f"gaussian_{key}"]["estimate"]-r["scores"][f"copy_replace_{key}"]["estimate"] for r in rows]
            differences.append(dict(law=name,gamma=gamma,**describe(delta)))
    export_csv(OUT/"oracle_summary.csv",oracle_summary);export_csv(OUT/"paired_signal_differences.csv",differences)
    plot=[]
    for row in truth["laws"]:
        if row["law"]["theta"]!=0: continue
        plot.append(dict(law=row["law"]["name"],gamma=.5,mixture=row["primary"]["C0"],gaussian=row["primary"]["C0"]))
        for sig in row["signals"]:
            plot.append(dict(law=row["law"]["name"],gamma=sig["gamma"],mixture=sig["mixture"]["C"],gaussian=sig["gaussian"]["C"]))
        plot.append(dict(law=row["law"]["name"],gamma=1.,mixture=1.,gaussian=1.))
    export_csv(OUT/"ceiling_curves.csv",plot)
    calibration=[]
    path=ROOT.parent/"outputs"/"nhanes_calibration.json"
    if path.exists():
        cal=json.loads(path.read_text());cells=cal["age_sex_cells"]
        meanage=sum(c["probability"]*c["age"] for c in cells)
        female=sum(c["probability"] for c in cells if c["sex"]==2)
        for name in bylaw:
            if not name.startswith("nhanes_"):continue
            rows=[r for r in oracles if r["law"]==name]
            for feature,target,vals in [
                ("primary_ten_year_incidence",cal["primary_incidence"],[r["primary_fraction"] for r in rows]),
                ("competing_ten_year_incidence",cal["competing_incidence"],[r["diagnostics"]["competing_fraction"] for r in rows]),
                ("mean_age",meanage,[r["diagnostics"]["calibrated_mean_age"] for r in rows]),
                ("female_fraction",female,[r["diagnostics"]["calibrated_female_fraction"] for r in rows])]:
                calibration.append(dict(law=name,feature=feature,calibration_target=target,**describe(vals)))
        export_csv(OUT/"nhanes_calibration_check.csv",calibration)
    write_json(OUT/"summary.json",dict(estimator=summary,oracle=oracle_summary,paired_differences=differences,
               main_config_hash=hash_file(ROOT/"MAIN_CONFIG_v1.json"),numerical_truth=truth,
               calibration_checks=calibration,replication_counts=dict(estimator=len(reps),oracle=len(oracles))))
    print("Exported performance and mechanism tables",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("phase",choices=["truth","pilot","freeze","main","report"]);ap.add_argument("--resume",action="store_true")
    ap.add_argument("--output-dir",type=Path,help="Fresh reproduction directory; frozen design remains unchanged")
    args=ap.parse_args()
    if args.output_dir is not None:OUT=args.output_dir.resolve()
    if args.phase=="truth":truth_phase()
    elif args.phase=="pilot":pilot_phase()
    elif args.phase=="freeze":freeze_phase()
    elif args.phase=="main":main_phase(args.resume)
    elif args.phase=="report":report_phase()
