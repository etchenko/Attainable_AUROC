"""NHANES III full survey refits and three matched horizons."""
import argparse
from dataclasses import asdict,dataclass
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from model import HERE,BASE,AGES,PHASES,THETA,LOWERS,Specification,Layout,points,reference,transform,inverse

SOURCE=HERE/'outputs/joined.csv'


def settings():
    return dict(primary=(Specification(),None),static_age=(Specification(age_time='none'),None),
      finer_time=(Specification(cuts=(0,12,24,48,60,72,96,120,144,180,216,240,270,277)),None),
      flexible_age=(Specification(age_time='spline'),None),
      common_phase=(Specification(cycle_baselines=False),None),
      centered=(Specification(embedding='centered'),None),
      missing_primary=(Specification(),'primary'),missing_competing=(Specification(),'competing'),
      horizon275=(Specification(horizon=275,cuts=(0,24,60,120,180,240,276)),None),
      horizon277=(Specification(horizon=277,cuts=(0,24,60,120,180,240,278)),None))


def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Specification):return asdict(v)
    raise TypeError(type(v).__name__)


def read_frame(spec,assignment=None):
    from data import frame
    return frame(spec.horizon,assignment)


@dataclass
class Data:
    layout:Layout
    units:np.ndarray
    stats:np.ndarray
    counts:dict


def prepare(frame,spec):
    layout=Layout(spec);f=frame.loc[frame.weight>0].copy()
    if np.any(~np.isfinite(f.weight)):raise reference.MethodError('finite_survey_weights')
    units=f[['stratum','psu']].drop_duplicates().sort_values(['stratum','psu']).to_numpy()
    lookup={tuple(v):i for i,v in enumerate(units)}
    group=np.array([lookup[v] for v in f[['stratum','psu']].itertuples(index=False,name=None)])
    use=f.domain.to_numpy(bool);g=f.loc[use]
    scale=float(f.weight.mean());w=g.weight.to_numpy()/scale
    age=(g.age.to_numpy()-40).astype(int);phase=(g.phase.to_numpy()==2).astype(int)
    ix=40*phase+age;month=g.month.to_numpy().astype(int);cause=g.cause.to_numpy().astype(int);unit=group[use]
    events=np.zeros((len(units),80,spec.horizon+1,2));alive=np.zeros((len(units),80))
    early=(cause!=0)&(month<=spec.horizon)
    np.add.at(events,(unit[early],ix[early],month[early],cause[early]-1),w[early])
    np.add.at(alive,(unit[~early],ix[~early]),w[~early])
    return Data(layout,units,layout.pack(events,alive),dict(n=len(g),primary=int((cause==1).sum()),
        competing=int((cause==2).sum()),full_n=len(f),weight_scale=scale,
        living_min_months=float(g.loc[g.living,'raw_month'].min())))


def replications(data):
    total=data.stats.sum(axis=0);rep=np.empty_like(data.stats);factors=np.zeros(len(data.units))
    for h in np.unique(data.units[:,0]):
        use=np.flatnonzero(data.units[:,0]==h);nh=len(use)
        if nh<2:raise reference.MethodError('lonely_full_design_stratum')
        sub=data.stats[use].sum(axis=0)
        rep[use]=total-data.stats[use]+(sub-data.stats[use])/(nh-1)
        factors[use]=(nh-1)/nh
    return rep,factors


def fit_all(data,nodes=512):
    layout=data.layout;stats=data.stats.sum(axis=0);fitted=layout.fit(stats)
    estimates=points(layout,stats,fitted['parameters'],nodes)
    rs,factors=replications(data);nr=len(rs)
    reps=np.full((nr,2,3,len(THETA),4),np.nan);parameters=np.full((nr,2,layout.p),np.nan);scores=np.full(nr,np.nan)
    failures=[]
    for i,v in enumerate(rs):
        try:
            fit=layout.fit(v,fitted['parameters']);parameters[i]=fit['parameters'];scores[i]=fit['max_score']
            reps[i]=points(layout,v,fit['parameters'],nodes)
        except (reference.MethodError,np.linalg.LinAlgError,FloatingPointError) as exc:
            failures.append(dict(replicate=i,stratum=float(data.units[i,0]),psu=float(data.units[i,1]),error=str(exc)))
    cov=np.full((2,3,len(THETA),4,4),np.nan);tcov=cov.copy();low=np.full_like(estimates,np.nan);high=low.copy();df=[];errors=[]
    for d,lower in enumerate(LOWERS):
        represented=data.stats[:,-160:-80][:,AGES>=lower].sum(axis=1)>0
        degrees=int(represented.sum()-len(np.unique(data.units[represented,0])));df.append(degrees)
        if failures or degrees<=0:errors.append('required_replicate_unavailable');continue
        delta=reps[:,d]-estimates[d]
        cov[d]=np.einsum('r,rhti,rhtj->htij',factors,delta,delta)
        try:
            center=transform(estimates[d]);delta=transform(reps[:,d])-center
            tcov[d]=np.einsum('r,rhti,rhtj->htij',factors,delta,delta)
            radius=student_t.ppf(.975,degrees)*np.sqrt(np.diagonal(tcov[d],axis1=-2,axis2=-1))
            low[d],high[d]=inverse(center-radius),inverse(center+radius);errors.append(None)
        except reference.MethodError as exc:errors.append(str(exc))
    # Both horizons and nested age domains share the same fitted replicates.
    joint=np.full((len(THETA),24,24),np.nan)
    if not failures:
        delta=(reps-estimates).transpose(0,3,1,2,4).reshape(nr,len(THETA),24)
        joint=np.einsum('r,rti,rtj->tij',factors,delta,delta)
    return dict(estimates=estimates,replicates=reps,replicate_parameters=parameters,
        replicate_max_scores=scores,covariance=cov,transformed_covariance=tcov,
        joint_covariance=joint,low=low,high=high,df=df,failures=failures,
        interval_errors=errors,factors=factors,fitted=fitted,total_stats=stats)


def diagnostics(frame,data,result):
    law=data.layout.law(result['fitted']['parameters'],result['total_stats']);rows=[];domains=[]
    for lower in LOWERS:
        g=frame.loc[frame.domain&(frame.age>=lower)]
        groups=[('overall',np.ones(len(g),bool))]
        groups += [(f'age{lo}_{hi}',g.age.between(max(lo,lower),hi)) for lo,hi in [(65,69),(70,74),(75,79)] if hi>=lower]
        groups += [(f'phase{c}',g.phase==c) for c in [1,2]]
        for end in [120,180,data.layout.spec.horizon]:
            selected=law.restrict(lower).truncate(data.layout.spec.edges[end+1])
            early=g.month<=end;p=(g.cause==1)&early;c=(g.cause==2)&early
            domains.append(dict(lower=lower,end=end,n=len(g),primary=int(p.sum()),competing=int(c.sum()),
                observed_primary=float(g.weight[p].sum()/g.weight.sum()),observed_competing=float(g.weight[c].sum()/g.weight.sum()),
                fitted_primary=float(selected.mass@selected.cause_incidence[:,0]),
                fitted_competing=float(selected.mass@selected.cause_incidence[:,1]),model_age_A=selected.model_age_auc()))
        for label,sel in groups:
            v=g.loc[sel];ix=(v.age.to_numpy()-40+40*(v.phase.to_numpy()==2)).astype(int)
            w=np.bincount(ix,weights=v.weight,minlength=80);w/=w.sum()
            for month in [0,12,24,60,96,120,144,180,216,240,270,data.layout.spec.horizon]:
                truncated=law.truncate(data.layout.spec.edges[month+1]);fit=w@truncated.cause_incidence
                for j in [1,2]:
                    obs=float(v.weight[(v.cause==j)&(v.month<=month)].sum()/v.weight.sum())
                    rows.append(dict(lower=lower,group=label,month=month,cause=j,observed=obs,fitted=float(fit[j-1]),
                                     residual=obs-fit[j-1],n=len(v)))
    return rows,domains


def run(name,output):
    config=json.loads((HERE/'CONFIG.json').read_text())
    for filename,h in config['source_sha256'].items():
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest()==h,filename
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==config['input_sha256']
    root=HERE.parents[3]
    for filename,h in config['dependency_sha256'].items():
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==h,filename
    output.mkdir(parents=True,exist_ok=False);start=time.perf_counter();spec,assignment=settings()[name]
    frame=read_frame(spec,assignment);data=prepare(frame,spec);r=fit_all(data)
    diag,domains=diagnostics(frame,data,r)
    fine=points(data.layout,r['total_stats'],r['fitted']['parameters'],2048)
    diff=abs(fine-r['estimates']);se=np.sqrt(np.diagonal(r['covariance'],axis1=-2,axis2=-1))
    r.update(setting=name,specification=spec,theta=THETA,lowers=LOWERS,ends=[120,180,spec.horizon],domains=domains,
        counts=data.counts,units=data.units,full_strata=len(np.unique(data.units[:,0])),full_psus=len(data.units),
        numerical_refinement=dict(maximum=float(diff.max()),maximum_to_se=float(np.nanmax(diff/se))),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),runtime=time.perf_counter()-start)
    arrays={k:r.pop(k) for k in ['replicates','replicate_parameters','replicate_max_scores','covariance',
                                 'transformed_covariance','joint_covariance','factors','total_stats']}
    np.savez_compressed(output/'all_refits.npz',**arrays)
    (output/'RESULTS.json').write_text(json.dumps(r,default=plain,indent=2)+'\n')
    pd.DataFrame(diag).to_csv(output/'observable_fit.csv',index=False)
    print(json.dumps(dict(setting=name,seconds=r['runtime'],failures=r['failures'],estimates=r['estimates'],
                          refinement=r['numerical_refinement']),default=plain),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--setting',choices=list(settings()),required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.setting,a.output)
