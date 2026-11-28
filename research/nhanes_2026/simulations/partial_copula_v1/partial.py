"""Fitted Clayton-Weibull partial-signal ceilings; read METHOD.md/PROTOCOL.md.

Exact positive-time iid observations, supplied theta and latent gamma.
This module does not fit a clinical signal or provide survey inference.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize, brentq
from scipy.special import expit, ndtr, ndtri, roots_legendre, log_ndtr
from scipy.stats import qmc

DEFAULT_GRID = dict(na=97, nz=601, nx=1537, amax=16., xlow=-35., xhigh=6., tail=10.)
NUMERICAL_SEED = 2026101611


def log_joint(a, b, theta):
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    if theta == 0:
        return -a-b
    x, y = theta*a, theta*b
    m = np.maximum(x, y)
    return -(m+np.log(np.exp(x-m)+np.exp(y-m)-np.exp(-m)))/theta


def log_copula_density(a, b, theta):
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    if theta == 0:
        return np.zeros_like(a, dtype=float)
    return np.log1p(theta)+(1+theta)*(a+b)+(2*theta+1)*log_joint(a,b,theta)


def conditional_survival(a, b, theta):
    return np.exp((1+theta)*(log_joint(a,b,theta)+a))


def conditional_hazard(a, uniform, theta):
    """Inverse CDF of competing SURVIVAL quantile given primary hazard a."""
    a, u = np.broadcast_arrays(np.asarray(a), np.asarray(uniform))
    if np.any((u<=0)|(u>=1)):
        raise ValueError('open_unit_conditional_quantile_required')
    if theta == 0:
        return -np.log(u)
    l = -theta/(1+theta)*np.log(u)
    return np.logaddexp(0.,theta*a+np.log(np.expm1(l)))/theta


def mixture_posterior(a, threshold, reported_hazard, theta, p):
    if not 0<=p<=1:
        raise ValueError('reliability_must_be_in_unit_interval')
    q = conditional_survival(a,threshold,theta)
    if p == 0:
        return q
    if p == 1:
        return (reported_hazard>threshold).astype(float)
    reliability = expit(np.log(p/(1-p))+log_copula_density(a,reported_hazard,theta))
    return reliability*(reported_hazard>threshold)+(1-reliability)*q


@lru_cache(maxsize=16)
def tau_from_gamma(gamma):
    if not .5<gamma<1:
        raise ValueError('interior_gamma_required_for_gaussian_density')
    def value(tau):
        return 2*quad(lambda x: ndtr(x/(np.sqrt(2)*tau))*expit(x)*expit(-x),
                      0,np.inf,epsabs=2e-12)[0]
    return float(brentq(lambda x:value(x)-gamma,1e-7,1e4,xtol=1e-11))


def adaptive_gaussian(a, log_threshold, z, theta, tau, margin='weibull'):
    """Separate, mode-scaled adaptive log-hazard posterior integral."""
    def logdensity(x):
        b=np.exp(x) if margin=='weibull' else -log_ndtr(-x)
        prior=x-b if margin=='weibull' else -.5*x*x-.5*np.log(2*np.pi)
        return float(prior+log_copula_density(a,b,theta)-(z+x)**2/(2*tau*tau))
    prior_high=max(7.,np.log1p(a)+5.)
    mesh=np.linspace(-90.,prior_high,501)
    mode0=mesh[np.argmax([logdensity(x) for x in mesh])]
    opt=minimize(lambda x:-logdensity(float(x[0])),[mode0],method='Nelder-Mead',
                 options=dict(xatol=1e-10,fatol=1e-10))
    mode=float(opt.x[0]);peak=logdensity(mode)
    low=min(-90.,mode-25*tau);high=max(prior_high,mode+25*tau)
    def density(x):
        if x>40.:
            # Far beyond supported fitted hazards; the prior is numerically zero.
            return 0.
        return np.exp(logdensity(x)-peak)
    def integrate(lo,hi):
        if hi<=lo:return 0.
        cuts=sorted({lo,hi,*([mode] if lo<mode<hi else [])})
        return sum(quad(density,x,y,epsabs=2e-11,epsrel=2e-10,limit=200)[0]
                   for x,y in zip(cuts[:-1],cuts[1:]))
    threshold=float(log_threshold)
    numerator=integrate(max(low,threshold),high)
    denominator=integrate(low,min(high,threshold))+numerator
    if not denominator>0:
        raise ArithmeticError('zero_gaussian_posterior_integral')
    return float(numerator/denominator)


class GaussianTable:
    """Conditional posterior grid fixed independently of fitted parameters/data."""
    def __init__(self,theta,gamma,settings=None,margin='weibull'):
        if margin not in ['weibull','lognormal']:raise ValueError('unknown_truth_margin')
        self.margin=margin;self.theta=float(theta);self.gamma=float(gamma)
        self.tau=tau_from_gamma(gamma) if margin=='weibull' else 1/np.tan(np.pi*(gamma-.5))
        self.settings=dict(DEFAULT_GRID if settings is None else settings)
        d=self.settings
        if margin=='lognormal':d.update(xlow=-12.,xhigh=12.)
        self.aa=np.linspace(0,np.sqrt(d['amax']),d['na'])**2
        self.xx=np.linspace(d['xlow'],d['xhigh'],d['nx'])
        self.zz=np.linspace(-d['xhigh']-d['tail']*self.tau,
                            -d['xlow']+d['tail']*self.tau,d['nz'])
        aa=[0.] if theta==0 else self.aa
        table=np.empty((len(aa),len(self.zz),len(self.xx)),np.float32)
        for i,a in enumerate(aa):
            hazard=np.exp(self.xx) if margin=='weibull' else -log_ndtr(-self.xx)
            prior=(self.xx-hazard if margin=='weibull' else -.5*self.xx**2-.5*np.log(2*np.pi))
            prior=prior+log_copula_density(a,hazard,theta)
            ll=prior[None,:]-(self.zz[:,None]+self.xx[None,:])**2/(2*self.tau*self.tau)
            ll-=ll.max(axis=1,keepdims=True)
            density=np.exp(ll)
            tail=-cumulative_trapezoid(density[:,::-1],self.xx[::-1],axis=1,initial=0)[:,::-1]
            table[i]=tail/tail[:,0,None]
        self.table=table
        axes=(self.zz,self.xx) if theta==0 else (self.aa,self.zz,self.xx)
        self.interpolator=RegularGridInterpolator(axes,table[0] if theta==0 else table,
                                                 bounds_error=True)

    def posterior(self,a,log_threshold,z):
        a,x,z=np.broadcast_arrays(np.asarray(a),np.asarray(log_threshold),np.asarray(z))
        shape=a.shape;a=a.ravel();x=x.ravel();z=z.ravel()
        inside=(x>=self.xx[0])&(x<=self.xx[-1])&(z>=self.zz[0])&(z<=self.zz[-1])
        if self.theta!=0:inside&=(a>=self.aa[0])&(a<=self.aa[-1])
        out=np.empty(len(a))
        inputs=np.column_stack((z[inside],x[inside])) if self.theta==0 else np.column_stack((a[inside],z[inside],x[inside]))
        out[inside]=self.interpolator(inputs)
        for j in np.flatnonzero(~inside):
            out[j]=adaptive_gaussian(a[j],x[j],z[j],self.theta,self.tau,self.margin)
        if not np.isfinite(out).all() or np.any((out < -1e-12)|(out > 1+1e-12)):
            raise ArithmeticError('invalid_gaussian_posterior')
        # Only interpolation roundoff is bounded; A/C/D/E are never clipped.
        return np.clip(out,0.,1.).reshape(shape),int((~inside).sum())


def nll_gradient(logpars,logtime,cause,theta):
    k1,l1,k2,l2=logpars;k1=np.exp(k1);k2=np.exp(k2)
    la=k1*(logtime-l1);lb=k2*(logtime-l2)
    if max(la.max(),lb.max())>100 or min(la.min(),lb.min()) < -600:
        return 1e100,np.zeros(4)
    a=np.exp(la);b=np.exp(lb);h=log_joint(a,b,theta)
    one=cause==1;two=cause==2;event=one|two
    ll=h.copy()
    ll[one]=np.log(k1)-logtime[one]+la[one]+theta*a[one]+(1+theta)*h[one]
    ll[two]=np.log(k2)-logtime[two]+lb[two]+theta*b[two]+(1+theta)*h[two]
    va=np.exp(theta*(a+h)) if theta else np.ones(len(a))
    vb=np.exp(theta*(b+h)) if theta else np.ones(len(a))
    factor=1+theta*event
    da=-factor*va;db=-factor*vb
    da[one]+=1/a[one]+theta;db[two]+=1/b[two]+theta
    gradient=np.array([np.mean(one+da*a*la),np.mean(-da*k1*a),
                       np.mean(two+db*b*lb),np.mean(-db*k2*b)])
    return float(-np.mean(ll)),-gradient


def fit_weibull(time,cause,horizon,theta=0.,start=None):
    t=np.asarray(time,float);c=np.asarray(cause)
    if t.ndim!=1 or c.shape!=t.shape or not len(t) or not np.isfinite(t).all() or (t<=0).any():
        raise ValueError('finite_positive_exact_times_and_matching_cause_required')
    if not np.isin(c,[0,1,2]).all() or not np.isfinite(theta) or theta<0:
        raise ValueError('known_cause_and_nonnegative_fixed_theta_required')
    if not np.isfinite(horizon) or horizon<=0:
        raise ValueError('positive_horizon_required')
    counts=[np.sum(c==k) for k in [1,2]]
    if min(counts)<2:
        raise ValueError('at_least_two_observed_events_per_cause_required')
    z=np.log(t/horizon);scales=np.log(np.sum(t/horizon)/np.asarray(counts))
    default=np.array([0.,scales[0],0.,scales[1]])
    starts=[default,np.array([np.log(1.3),scales[0]-.25,np.log(1.3),scales[1]-.25])]
    if start is not None:starts=[np.asarray(start,float),default]
    bounds=[(-2.3,2.3),(-6.,6.),(-2.3,2.3),(-6.,6.)]
    candidates=[];attempts=[]
    for initial in starts:
        r=minimize(nll_gradient,initial,args=(z,c,theta),jac=True,method='L-BFGS-B',bounds=bounds,
                   options=dict(ftol=1e-12,gtol=2e-7,maxiter=350,maxls=30))
        value,gradient=nll_gradient(r.x,z,c,theta)
        bound=min(min(v-lo,hi-v) for v,(lo,hi) in zip(r.x,bounds))
        usable=np.isfinite(value) and np.max(np.abs(gradient))<2e-5 and bound>1e-5
        attempts.append(dict(success=bool(r.success),usable=bool(usable),message=str(r.message),
                             nll=value,gradient_max=float(np.max(np.abs(gradient))),iterations=int(r.nit)))
        if usable:candidates.append((value,r.x,gradient))
    if not candidates:
        raise ArithmeticError('no_interior_converged_weibull_fit: '+str(attempts))
    value,pars,grad=min(candidates,key=lambda v:v[0])
    p=dict(shape1=float(np.exp(pars[0])),scale1=float(horizon*np.exp(pars[1])),
           shape2=float(np.exp(pars[2])),scale2=float(horizon*np.exp(pars[3])),theta=float(theta),horizon=float(horizon))
    return dict(params=p,logpars=pars.tolist(),mean_nll=value,gradient_max=float(np.max(np.abs(grad))),attempts=attempts)


def posterior_auc(score,mass):
    score=np.asarray(score).ravel();mass=np.asarray(mass).ravel()
    if not np.isfinite(score).all() or np.any((score<0)|(score>1)) or np.any(mass<0):
        raise ArithmeticError('invalid_posterior_law')
    if abs(mass.sum()-1)>1e-10:raise ArithmeticError('posterior_mass_not_one')
    order=np.argsort(score,kind='stable');s=score[order];w=mass[order]
    mu=float(np.dot(s,w))
    if not 0<mu<1:raise ArithmeticError('both_posterior_outcomes_required')
    distance=2*np.dot(w,s*(np.cumsum(w)-w)-(np.cumsum(w*s)-w*s))
    return float(.5+distance/(4*mu*(1-mu))),mu


@lru_cache(maxsize=8)
def integration_nodes(power=13,seed=NUMERICAL_SEED):
    return qmc.Sobol(3,scramble=True,seed=seed).random_base2(power)


def hazard_at(t,p,kind):
    if p.get('family')=='lognormal':
        return -log_ndtr(-(np.log(t)-p[f'location{kind}'])/p[f'sd{kind}'])
    return (t/p[f'scale{kind}'])**p[f'shape{kind}']


def time_at(a,p,kind):
    if p.get('family')=='lognormal':
        return np.exp(p[f'location{kind}']-p[f'sd{kind}']*ndtri(np.exp(-a)))
    return p[f'scale{kind}']*a**(1/p[f'shape{kind}'])


@lru_cache(maxsize=8)
def legendre_rule(n):
    return roots_legendre(n)


def primary_law(p,n=800):
    z,w=legendre_rule(n);h=hazard_at(p['horizon'],p,1)
    a=(z+1)*h/2;mass=w*h/2*np.exp(-a)
    s=time_at(a,p,1);b=hazard_at(s,p,2)
    q=conditional_survival(a,b,p['theta'])
    return np.r_[0.,q],np.r_[np.exp(-h),mass]


def posterior_law(p,family,gamma,table=None,power=13,seed=NUMERICAL_SEED):
    if family not in ['mixture','gaussian'] or not .5<=gamma<=1:
        raise ValueError('known_family_and_gamma_in_half_to_one_required')
    if gamma==.5:return (*primary_law(p),dict(out_of_grid=0))
    if gamma==1:
        s,w=primary_law(p);mu=np.dot(s,w)
        return np.array([0.,1.]),np.array([1-mu,mu]),dict(out_of_grid=0)
    u=integration_nodes(power,seed);n=len(u)
    h=hazard_at(p['horizon'],p,1);eligible=-np.expm1(-h)
    a=-np.log1p(-eligible*u[:,0]);t=time_at(a,p,1)
    b=hazard_at(t,p,2);bh=conditional_hazard(a,u[:,1],p['theta'])
    if family=='mixture':
        reliability=np.sqrt(6*gamma-2)-1
        if p['theta']==0:
            base,weights=primary_law(p)
            q=base[1:];w=weights[1:]
            return (np.r_[0.,(1-reliability)*q,reliability+(1-reliability)*q],
                    np.r_[weights[0],w*(1-q),w*q],dict(out_of_grid=0,reliability=float(reliability)))
        q=conditional_survival(a,b,p['theta']);marginal=np.exp(-b)
        reports=[conditional_hazard(a,q*u[:,1],p['theta']),
                 conditional_hazard(a,q+(1-q)*u[:,1],p['theta']),
                 -np.log(marginal*u[:,1]),-np.log(marginal+(1-marginal)*u[:,1])]
        score=np.r_[0.,*[mixture_posterior(a,b,v,p['theta'],reliability) for v in reports]]
        mass=np.r_[np.exp(-h),eligible/n*reliability*q,eligible/n*reliability*(1-q),
                   eligible/n*(1-reliability)*marginal,eligible/n*(1-reliability)*(1-marginal)]
        return score,mass,dict(out_of_grid=0,reliability=float(reliability))
    if table is None or table.theta!=p['theta'] or table.gamma!=gamma:
        raise ValueError('matching_conditional_gaussian_table_required')
    x=np.log(bh) if table.margin=='weibull' else -ndtri(np.exp(-bh))
    threshold=np.log(b) if table.margin=='weibull' else -ndtri(np.exp(-b))
    z=-x+table.tau*ndtri(u[:,2])
    score,outside=table.posterior(a,threshold,z)
    sigma=table.tau/p['shape2'] if table.margin=='weibull' else table.tau*p['sd2']
    return np.r_[0.,score],np.r_[np.exp(-h),np.full(n,eligible/n)],dict(out_of_grid=outside,sigma=sigma)


def ceilings(p,tables,power=13):
    out={}
    for family in ['mixture','gaussian']:
        for gamma in [.6,.8]:
            s,w,d=posterior_law(p,family,gamma,tables.get((p['theta'],gamma)),power)
            value,mu=posterior_auc(s,w)
            out[f'{family}_{gamma:.1f}']=dict(C=value,mu=mu,**d)
    return out


def signal_scores(t1,t2,p,family,gamma,uniform,replace_uniform,normal,table=None):
    a=hazard_at(t1,p,1);b=hazard_at(t1,p,2)
    if family=='mixture':
        reliability=np.sqrt(6*gamma-2)-1
        v=time_at(-np.log(replace_uniform),p,2)
        u=np.where(uniform<reliability,t2,v)
        score=mixture_posterior(a,b,hazard_at(u,p,2),p['theta'],reliability)
    else:
        eligible=t1<=p['horizon'];score=np.zeros(len(t1))
        if table.margin=='weibull':
            z=-p['shape2']*np.log(t2[eligible]/p['scale2'])+table.tau*normal[eligible]
            threshold=np.log(b[eligible])
        else:
            z=-(np.log(t2[eligible])-p['location2'])/p['sd2']+table.tau*normal[eligible]
            threshold=(np.log(t1[eligible])-p['location2'])/p['sd2']
        score[eligible],_=table.posterior(a[eligible],threshold,z)
    return (t1<=p['horizon'])*score
