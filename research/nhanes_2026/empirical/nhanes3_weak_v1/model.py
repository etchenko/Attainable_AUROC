"""NHANES III phase-conditioned hazards; oracle marginalizes phase before ranking.

The frozen fifteen-year implementation supplies generic grouped likelihood,
optimizer and mixed-posterior integration. Only age/phase design, supported
horizon and matched endpoints are extended here. No previous file is edited.
"""
from dataclasses import dataclass
from pathlib import Path
import importlib.util,sys
import numpy as np

HERE=Path(__file__).resolve().parent
BACKEND=HERE.parent/'fifteen_year_v1/model.py'
module=importlib.util.spec_from_file_location('_nhanes15_backend',BACKEND)
backend=importlib.util.module_from_spec(module);sys.modules[module.name]=backend;module.loader.exec_module(backend)
reference=backend.reference;fast_ceiling=backend.fast_ceiling
transform=backend.transform;inverse=backend.inverse
ceiling_time=backend.ceiling_time;ceiling_mass=backend.ceiling_mass;JointLaw=backend.JointLaw
AGES=backend.AGES;PHASES=np.repeat([1,2],40)
THETA=(0.,.25,.5,1.,2.,4.,)  # zero primary; .25/.5/1 weak; 2/4 secondary
LOWERS=(70,65)
BASE=backend.BASE

@dataclass(frozen=True)
class Specification:
    horizon:int=276
    cuts:tuple=(0,24,60,120,180,240,277)
    embedding:str='left'
    age_time:str='linear'
    cycle_baselines:bool=True  # generic backend option; categories mean PHASE here
    def __post_init__(self):
        if self.horizon not in (275,276,277) or self.cuts[0]!=0 or self.cuts[-1]!=self.horizon+1:raise reference.MethodError('nhanes3_supported_specification')
        if self.age_time not in ('none','linear','spline') or self.embedding not in ('left','centered'):raise reference.MethodError('nhanes3_model_option')
    @property
    def intervals(self):return len(self.cuts)-1
    @property
    def nb(self):return self.intervals*(2 if self.cycle_baselines else 1)
    @property
    def dimension(self):return self.nb+4+int(not self.cycle_baselines)+{'none':0,'linear':4,'spline':16}[self.age_time]
    @property
    def edges(self):
        out=np.arange(self.horizon+2,dtype=float)
        if self.embedding=='centered':out[1:]-=.5
        return out
    def design(self,age=AGES,phase=PHASES):
        labels=np.arange(self.horizon+1);k=np.searchsorted(self.cuts,labels,side='right')-1
        c=(np.asarray(phase)==2).astype(int);X=np.zeros((len(age),len(labels),self.dimension))
        for g in range(len(age)):X[g,np.arange(len(labels)),k+c[g]*self.intervals if self.cycle_baselines else k]=1.
        B=reference.age_basis(age);X[:,:,self.nb:self.nb+4]=B[:,None,:];pos=self.nb+4
        if not self.cycle_baselines:X[:,:,pos]=c[:,None];pos+=1
        if self.age_time!='none':
            cov=((np.asarray(age)-60)/20)[:,None] if self.age_time=='linear' else B
            for boundary in [60,120,180,240]:
                X[:,:,pos:pos+cov.shape[1]]=cov[:,None,:]*(labels>=boundary)[None,:,None];pos+=cov.shape[1]
        return X

class Layout(backend.Layout):
    def __post_init__(self):
        super().__post_init__()
        self.cuts=np.array(sorted(set(self.spec.cuts)|{60,120,121,180,181,240}),int)
        self.breaks=self.spec.edges[self.cuts];self.design=self.spec.design()[:,self.cuts[:-1]]
        self.nk=len(self.cuts)-1;self.size=80*self.nk*(3+self.m)+160
    def law(self,parameters,stats):
        h=np.exp(np.einsum('gkp,jp->gkj',self.design,np.asarray(parameters)))
        return JointLaw(AGES,PHASES,self.unpack(stats)[3],self.breaks,h)
    # Inherited optimizer checks fixed first/second group masks. The original
    # category names1999/2001 do not enter a hazard, weight or score calculation.

def points(layout,stats,parameters,nodes=512):
    cause,_,_,aw=layout.unpack(stats);law=layout.law(parameters,stats)
    values=np.empty((2,3,len(THETA),4))
    for d,lower in enumerate(LOWERS):
        use=AGES>=lower
        for t,end in enumerate([120,180,layout.spec.horizon]):
            cases=cause[:,layout.cuts[:-1]<end+1,0].sum(axis=1)
            A=reference.weighted_auc(AGES[use],cases[use],(aw-cases)[use])
            selected=law.restrict(lower).truncate(layout.spec.edges[end+1])
            C=np.array([ceiling_time(selected,theta,nodes) for theta in THETA])
            if np.any(C<selected.model_age_auc()-1e-6):raise reference.MethodError('age_score_information_order')
            values[d,t]=np.column_stack([np.full(len(THETA),A),C,C-A,A/C])
    return values

def monthly_probabilities(spec,parameters):return backend.monthly_probabilities(spec,parameters)
