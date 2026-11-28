"""Cycle-stratified observed hazards and cycle-marginal primary-time oracle."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'ceiling_v1/survey_v1'
sys.path.insert(0,str(BASE))
from fast import Layout as PreviousLayout,reference,fast_ceiling,transform,inverse

AGES=np.tile(np.arange(40.,80.),2)
CYCLES=np.repeat([1999,2001],40)
THETA=(0.,.5,1.,2.,4.)
LOWERS=(70,65)


@dataclass(frozen=True)
class Specification:
    horizon:int=180
    cuts:tuple=(0,24,60,120,181)
    embedding:str='left'
    age_time:str='linear'
    cycle_baselines:bool=True

    def __post_init__(self):
        if self.horizon not in (179,180,181) or self.cuts[0]!=0 or self.cuts[-1]!=self.horizon+1:
            raise reference.MethodError('fifteen_year_supported_cuts')
        if self.age_time not in ('none','linear','spline') or self.embedding not in ('left','centered'):
            raise reference.MethodError('fifteen_year_specification')

    @property
    def intervals(self):return len(self.cuts)-1
    @property
    def nb(self):return self.intervals*(2 if self.cycle_baselines else 1)
    @property
    def dimension(self):
        return self.nb+4+int(not self.cycle_baselines)+{'none':0,'linear':2,'spline':8}[self.age_time]
    @property
    def edges(self):
        out=np.arange(self.horizon+2,dtype=float)
        if self.embedding=='centered':out[1:]-=.5
        return out

    def design(self,age=AGES,cycle=CYCLES):
        labels=np.arange(self.horizon+1)
        k=np.searchsorted(self.cuts,labels,side='right')-1
        c=(np.asarray(cycle)==2001).astype(int)
        X=np.zeros((len(age),len(labels),self.dimension))
        for g in range(len(age)):
            X[g,np.arange(len(labels)),k+c[g]*self.intervals if self.cycle_baselines else k]=1.
        B=reference.age_basis(age);X[:,:,self.nb:self.nb+4]=B[:,None,:]
        pos=self.nb+4
        if not self.cycle_baselines:X[:,:,pos]=c[:,None];pos+=1
        if self.age_time!='none':
            cov=((np.asarray(age)-60)/20)[:,None] if self.age_time=='linear' else B
            for boundary in [60,120]:
                X[:,:,pos:pos+cov.shape[1]]=cov[:,None,:]*(labels>=boundary)[None,:,None]
                pos+=cov.shape[1]
        return X


class JointLaw(reference.EventLaw):
    """Unique support IDs, with actual age/cycle separately retained."""
    def __init__(self,age,cycle,mass,breaks,hazards):
        super().__init__(np.arange(len(age),dtype=float),mass,breaks,hazards)
        self.marker_age=np.asarray(age);self.cycle=np.asarray(cycle)
        self.na=len(age)//2
        if len(age)!=2*self.na or not np.array_equal(self.marker_age[:self.na],self.marker_age[self.na:]):
            raise reference.MethodError('paired_cycle_age_support')

    def model_age_auc(self):
        p=self.cause_incidence[:,0]
        return reference.weighted_auc(self.marker_age,self.mass*p,self.mass*(1-p))

    def restrict(self,lower):
        use=self.marker_age>=lower
        return JointLaw(self.marker_age[use],self.cycle[use],self.mass[use],self.breaks,self.hazards[use])

    def truncate(self,tau):
        edges=np.r_[self.breaks[self.breaks<tau],tau]
        k=np.searchsorted(self.breaks,edges[:-1],side='right')-1
        return JointLaw(self.marker_age,self.cycle,self.mass,edges,self.hazards[:,k])


class Layout(PreviousLayout):
    def __post_init__(self):
        self.cuts=np.array(sorted(set(self.spec.cuts)|{60,120,121}),int)
        self.breaks=self.spec.edges[self.cuts]
        self.design=self.spec.design()[:,self.cuts[:-1]]
        self.width_values=np.unique(np.diff(self.spec.edges));self.m=len(self.width_values)
        self.nk=len(self.cuts)-1;self.p=self.spec.dimension
        self.size=80*self.nk*(3+self.m)+160

    def pack(self,events,survivors):
        e=np.asarray(events);s=np.asarray(survivors)
        if e.shape[-3:]!=(80,self.spec.horizon+1,2) or s.shape!=e.shape[:-2]:
            raise reference.MethodError('fifteen_year_count_shape')
        total=e.sum(axis=-1)
        after=np.cumsum(total[...,::-1],axis=-1)[...,::-1]-total+s[...,None]
        exposure=np.empty(e.shape[:-2]+(self.nk,));cause=np.empty(e.shape[:-2]+(self.nk,2))
        count=np.zeros(e.shape[:-2]+(self.nk,self.m));width=np.diff(self.spec.edges)
        for k,(lo,hi) in enumerate(zip(self.cuts[:-1],self.cuts[1:])):
            exposure[...,k]=np.sum(after[...,lo:hi]*width[lo:hi],axis=-1)
            cause[...,k,:]=np.sum(e[...,lo:hi,:],axis=-2)
            for j,w in enumerate(self.width_values):
                use=np.flatnonzero(width[lo:hi]==w)+lo
                count[...,k,j]=np.sum(total[...,use],axis=-1)
        aw=s+total.sum(axis=-1);short=e[...,:121,0].sum(axis=-1);lead=e.shape[:-3]
        return np.concatenate([cause.reshape(lead+(-1,)),exposure.reshape(lead+(-1,)),
                               count.reshape(lead+(-1,)),aw,short],axis=-1)

    def unpack(self,stats):
        v=np.asarray(stats,float);n=80*self.nk
        if v.shape!=(self.size,):raise reference.MethodError('fifteen_year_statistic_shape')
        return (v[:2*n].reshape(80,self.nk,2),v[2*n:3*n].reshape(80,self.nk),
                v[3*n:(3+self.m)*n].reshape(80,self.nk,self.m),v[-160:-80])

    def fit(self,stats,initial=None):
        cause,_,_,aw=self.unpack(stats)
        if aw.sum()<=0 or np.min(aw)<-1e-7 or np.min(cause)<-1e-7:
            raise reference.MethodError('invalid_fifteen_year_statistics')
        if aw.sum()-cause.sum()<=0:raise reference.MethodError('event_free_support')
        for c in ([0,1] if self.spec.cycle_baselines else [None]):
            rows=np.ones(80,bool) if c is None else CYCLES==[1999,2001][c]
            for lo,hi in zip(self.spec.cuts[:-1],self.spec.cuts[1:]):
                k=(self.cuts[:-1]>=lo)&(self.cuts[:-1]<hi)
                if np.any(cause[rows][:,k].sum(axis=(0,1))<=0):
                    raise reference.MethodError('cycle_baseline_cause_support')
        if np.linalg.matrix_rank(self.design[aw>0].reshape(-1,self.p))<self.p:
            raise reference.MethodError('fifteen_year_design_rank')
        cold=np.zeros((2,self.p))
        for j in range(2):cold[j,:self.spec.nb]=np.log(cause[:,:,j].sum()/aw.sum()/self.breaks[-1])
        starts=[cold.ravel()] if initial is None else [np.asarray(initial).ravel(),cold.ravel()]
        attempts=[]
        for start in starts:
            b=start.copy();trace=[];accepted=False
            for iteration in range(80):
                value,g,H=self.objective(b,stats);score=float(np.max(abs(g)))
                if H is None:break
                eig=np.linalg.eigvalsh(H);trace.append([value,score,float(eig[0])])
                if score<3e-10:
                    accepted=eig[0]>1e-10 and eig[-1]/eig[0]<1e10;break
                step=np.linalg.solve(H+max(0.,1e-7-eig[0])*np.eye(len(b)),g)
                length=1.;descent=float(g@step)
                while length>=2**-25:
                    candidate=b-length*step
                    if self.objective(candidate,stats,False)[0]<=value-1e-4*length*descent+1e-14:
                        b=candidate;break
                    length/=2
                else:break
            attempts.append(dict(iterations=len(trace),accepted=bool(accepted),final=trace[-1] if trace else None))
            if accepted:return dict(parameters=b.reshape(2,self.p),nll=float(value),max_score=score,
                                    min_information=float(eig[0]),condition=float(eig[-1]/eig[0]),attempts=attempts)
        raise reference.MethodError('fifteen_year_fit_failed: '+str(attempts))

    def law(self,parameters,stats):
        h=np.exp(np.einsum('gkp,jp->gkj',self.design,np.asarray(parameters)))
        return JointLaw(AGES,CYCLES,self.unpack(stats)[3],self.breaks,h)


def log_primary_edges(law,theta):
    if theta==0:
        after=-np.cumsum(law.hazards[:,:,0]*np.diff(law.breaks),axis=1)
    else:
        share=law.hazards[:,:,0]/law.total
        change=np.expm1(theta*law.increments)*np.exp(theta*law.before)
        after=-np.log1p(np.cumsum(share*change,axis=1))/theta
    return np.c_[np.zeros(len(law.mass)),after]


def densities(law,theta,offset):
    """offset has shape (2,age,interval,node); identical or cycle-specific times."""
    na=law.na;k=len(law.breaks)-1
    total=law.total.reshape(2,na,k,1);h1=law.hazards[:,:,0].reshape(2,na,k,1)
    before=law.before.reshape(2,na,k,1)
    left=log_primary_edges(law,theta)[:,:-1].reshape(2,na,k,1)
    logS=-before-total*offset
    if theta==0:logL=left-h1*offset
    else:
        change=np.log(h1/total)+theta*before+np.log(np.expm1(theta*total*offset))
        logL=-np.logaddexp(-theta*left,change)/theta
    latent=h1*np.exp(-theta*logS+(1+theta)*logL)
    observed=h1*np.exp(logS)
    return observed,latent


def ceiling_time(law,theta,nodes=512):
    """Posterior cycle is integrated out conditional on exact T1 and age."""
    u,w=reference._gauss(nodes);width=np.diff(law.breaks)
    offset=np.broadcast_to(width[None,None,:,None]*u,(2,law.na,len(width),nodes))
    observed,latent=densities(law,theta,offset)
    pi=law.mass.reshape(2,law.na,1,1)
    denominator=np.sum(pi*latent,axis=0);numerator=np.sum(pi*observed,axis=0)
    q=numerator/denominator
    weight=denominator*width[None,:,None]*w
    atom=float(law.mass@np.exp(log_primary_edges(law,theta)[:,-1]))
    result=reference.posterior_auc(np.r_[0.,q.ravel()],np.r_[atom,weight.ravel()])
    p=float(law.mass@law.cause_incidence[:,0])
    if abs(result['p']-p)>1e-8:raise reference.MethodError('cycle_marginal_incidence_identity')
    return result['C']


def ceiling_mass(law,theta,nodes=512):
    """Independent node construction: each conditional cycle's primary mass."""
    u,w=reference._gauss(nodes);k=len(law.breaks)-1
    edges=log_primary_edges(law,theta);left=edges[:,:-1];right=edges[:,1:]
    fraction=-np.expm1(right-left)
    target=left[:,:,None]+np.log1p(-fraction[:,:,None]*u)
    h1=law.hazards[:,:,0]
    if theta==0:offset=-(target-left[:,:,None])/h1[:,:,None]
    else:
        delta=-theta*(target-left[:,:,None])
        change=-theta*left[:,:,None]+np.log(np.expm1(delta))-np.log(h1/law.total)[:,:,None]-theta*law.before[:,:,None]
        offset=np.logaddexp(0.,change)/(theta*law.total[:,:,None])
    offset=offset.reshape(2,law.na,k,nodes)
    observed,latent=densities(law,theta,offset)
    other_observed,other_latent=densities(law,theta,np.flip(offset,axis=0))
    pi=law.mass.reshape(2,law.na,1,1);otherpi=np.flip(pi,axis=0)
    q=(pi*observed+otherpi*np.flip(other_observed,axis=0))/(pi*latent+otherpi*np.flip(other_latent,axis=0))
    weight=law.mass[:,None,None]*np.exp(left)[:,:,None]*fraction[:,:,None]*w
    atom=float(law.mass@np.exp(edges[:,-1]))
    return reference.posterior_auc(np.r_[0.,q.ravel()],np.r_[atom,weight.ravel()])['C']


def points(layout,stats,parameters,nodes=512):
    cause,_,_,aw=layout.unpack(stats);long=cause[:,:,0].sum(axis=1);short=stats[-80:]
    law=layout.law(parameters,stats);values=np.empty((2,2,5,4))
    for d,lower in enumerate(LOWERS):
        use=AGES>=lower
        for t,end in enumerate([120,layout.spec.horizon]):
            cases=short if t==0 else long
            A=reference.weighted_auc(AGES[use],cases[use],(aw-cases)[use])
            selected=law.restrict(lower).truncate(layout.spec.edges[end+1])
            C=np.array([ceiling_time(selected,theta,nodes) for theta in THETA])
            if np.any(C<selected.model_age_auc()-1e-6):raise reference.MethodError('age_score_oracle_order')
            values[d,t]=np.column_stack([np.full(5,A),C,C-A,A/C])
    return values


def monthly_probabilities(spec,parameters):
    eta=np.einsum('gmp,jp->gmj',spec.design(),np.asarray(parameters))
    rates=np.exp(eta);total=rates.sum(axis=-1);inc=total*np.diff(spec.edges)
    before=np.cumsum(inc,axis=1)-inc
    event=np.exp(-before[:,:,None])*rates/total[:,:,None]*(-np.expm1(-inc))[:,:,None]
    return dict(event=event,survival=np.exp(-inc.sum(axis=1)),rates=rates)
