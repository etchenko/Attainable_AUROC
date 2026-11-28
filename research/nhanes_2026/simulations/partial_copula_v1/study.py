"""Versioned Task 1 study: truth, pilot, freeze, main, report. See PROTOCOL.md."""
from __future__ import annotations
import argparse,csv,gc,hashlib,importlib.util,json,multiprocessing,os,platform,sys,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import scipy
from scipy.signal import fftconvolve
from scipy.special import ndtr
import partial as method

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=HERE/'outputs'
sys.path.insert(0,str(HERE.parent));import run_study as legacy
sys.path.insert(0,str(HERE.parent/'joint_v1'));import joint
SEED=2026101619
KEYS=['mixture_0.6','mixture_0.8','gaussian_0.6','gaussian_0.8']
TABLES={}
LAWS=[dict(name='independent_exponential',shape1=1.,scale1=1.,shape2=1.,scale2=1.,theta=0.,horizon=1.),
      dict(name='dependent_exponential',shape1=1.,scale1=1.,shape2=1.,scale2=1.,theta=1.,horizon=1.),
      dict(name='dependent_weibull',shape1=1.4,scale1=1.,shape2=2.,scale2=.8,theta=1.,horizon=1.),
      dict(name='nonoptimal_ranking',shape1=1.,scale1=.25,shape2=1.,scale2=1.,theta=1.,horizon=1.),
      dict(name='lognormal_misspecification',family='lognormal',location1=0.,sd1=.8,location2=0.,sd2=.8,theta=1.,horizon=1.)]
SCENARIOS=[dict(name='independent_baseline',law=0,n=500,fit_theta=0.,censor='independent_0.7',inference=True),
           dict(name='dependent_baseline',law=1,n=500,fit_theta=1.,censor='independent_0.7',inference=True),
           dict(name='dependent_n2000',law=1,n=2000,fit_theta=1.,censor='independent_0.7',inference=False),
           dict(name='dependent_weibull',law=2,n=500,fit_theta=1.,censor='independent_0.7',inference=False),
           dict(name='nonoptimal_ranking',law=3,n=500,fit_theta=1.,censor='independent_0.7',inference=False),
           dict(name='heavy_censoring',law=1,n=500,fit_theta=1.,censor='independent_2.0',inference=False),
           dict(name='wrong_theta',law=1,n=500,fit_theta=0.,censor='independent_0.7',inference=False),
           dict(name='informative_censoring',law=1,n=500,fit_theta=1.,censor='informative_T1',inference=False),
           dict(name='lognormal_misspecification',law=4,n=500,fit_theta=1.,censor='independent_0.7',inference=False)]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def preserve_manifest():
    files=list((ROOT/'Attainable_AUROC').rglob('*.tex'))
    original=HERE.parent
    files += [original/p for p in ['run_study.py','MAIN_CONFIG_v1.json','ADEMP_PROTOCOL.md','validate_marker_truth.py']]
    files += list((original/'outputs/v1').glob('*'))
    files += [original/'joint_v1'/p for p in ['CONFIG.json','PROTOCOL.md','run_joint.py','joint.py','joint_assessment.R','validate_joint.py','audit_joint.py']]
    files += list((original/'joint_v1/outputs').glob('*'))
    files += list((original.parent/'methods').glob('grouped_clayton.*'))
    return {str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}
def verify_manifest(manifest):
    for path,digest in manifest.items():
        assert sha(ROOT/path)==digest,'Preserved source changed: '+path

def table(theta,gamma,margin='weibull'):
    key=(theta,gamma,margin)
    if key not in TABLES:TABLES[key]=method.GaussianTable(theta,gamma,margin=margin)
    return TABLES[key]
def prepare():
    for theta in [0.,1.]:
        for gamma in [.6,.8]:table(theta,gamma)
    for gamma in [.6,.8]:table(1.,gamma,'lognormal')

def draw(rng,n,p):
    if p.get('family')=='lognormal':
        base=dict(p,shape1=1.,scale1=1.,shape2=1.,scale2=1.,family='exponential')
        a,b=legacy.draw_times(rng,n,base)
        return method.time_at(a,p,1),method.time_at(b,p,2)
    return legacy.draw_times(rng,n,p)

def generate(scenario,rep,stream=0):
    index=scenario['index'];p=LAWS[scenario['law']];n=scenario['n']
    data_seed=[SEED,10,stream,index,rep];marker_seed=[SEED,20,stream,index,rep]
    rng=np.random.default_rng(data_seed);t1,t2=draw(rng,n,p)
    tt,cc,fraction=legacy.observed_sample(rng,t1,t2,p,scenario['censor'])
    mrng=np.random.default_rng(marker_seed)
    u,v,z=mrng.random(n),mrng.random(n),mrng.normal(size=n)
    eps=mrng.normal(size=(n,4));markers=[]
    margin='lognormal' if p.get('family')=='lognormal' else 'weibull'
    for j,key in enumerate(KEYS):
        family,g=key.split('_');g=float(g)
        m=method.signal_scores(t1,t2,p,family,g,u,v,z,table(p['theta'],g,margin))
        markers.append(m+.05*eps[:,j])
    return tt,cc,np.column_stack(markers),fraction,data_seed,marker_seed

def evaluate(tt,cc,marker,horizon,theta,start=None,power=13):
    fit=method.fit_weibull(tt,cc,horizon,theta,start)
    result=method.ceilings(fit['params'],{(theta,g):table(theta,g) for g in [.6,.8]},power)
    c=np.array([result[k]['C'] for k in KEYS])
    a,diag=joint.observed_auc(tt,cc,marker,horizon)
    score,mass=method.primary_law(fit['params']);incidence=float(np.dot(score,mass))
    return dict(A=a.tolist(),C=c.tolist(),D=(c-a).tolist(),E=(a/c).tolist(),
                logpars=fit['logpars'],parameters=fit['params'],mean_nll=fit['mean_nll'],
                gradient_max=fit['gradient_max'],fit_attempts=fit['attempts'],
                sigma=[method.tau_from_gamma(g)/fit['params']['shape2'] for g in [.6,.8]],
                fitted_incidence=incidence,ipcw_incidence=diag['case_mass'],
                numerical_incidence_error=max(abs(result[k]['mu']-incidence) for k in KEYS),
                out_of_grid=sum(result[k]['out_of_grid'] for k in KEYS))

def one(task):
    scenario,rep,stream=task;starttime=time.perf_counter()
    tt,cc,marker,fraction,data_seed,marker_seed=generate(scenario,rep,stream)
    record=dict(scenario=scenario['name'],replication=rep,data_seed=data_seed,marker_seed=marker_seed,
                bootstrap_seed=[SEED,30,stream,scenario['index'],rep],censor_fraction=fraction,
                observation_marker_hash=hashlib.sha256(tt.tobytes()+cc.tobytes()+marker.tobytes()).hexdigest(),
                bootstrap_requested=scenario['bootstrap'],bootstrap=[])
    try:
        point=evaluate(tt,cc,marker,1.,scenario['fit_theta'])
        record.update(status='success',**point)
    except Exception as exc:
        record.update(status='failure',reason=str(exc),elapsed_seconds=time.perf_counter()-starttime)
        return record
    rng=np.random.default_rng(record['bootstrap_seed']);indexhash=hashlib.sha256()
    for b in range(scenario['bootstrap']):
        index=rng.integers(0,len(tt),len(tt));indexhash.update(index.astype(np.int64).tobytes())
        try:
            fit=evaluate(tt[index],cc[index],marker[index],1.,scenario['fit_theta'],point['logpars'])
            record['bootstrap'].append(dict(replication=b,status='success',A=fit['A'],C=fit['C'],
                                            logpars=fit['logpars'],sigma=fit['sigma'],
                                            numerical_incidence_error=fit['numerical_incidence_error'],
                                            gradient_max=fit['gradient_max'],out_of_grid=fit['out_of_grid']))
        except Exception as exc:
            record['bootstrap'].append(dict(replication=b,status='failure',reason=str(exc)))
    record['bootstrap_index_hash']=indexhash.hexdigest()
    record['bootstrap_failures']=sum(b['status']!='success' for b in record['bootstrap'])
    record['interval_eligible']=bool(scenario['bootstrap'] and not record['bootstrap_failures'])
    if record['interval_eligible']:
        a=np.array([b['A'] for b in record['bootstrap']]);c=np.array([b['C'] for b in record['bootstrap']])
        intervals=[]
        for j,key in enumerate(KEYS):
            item={}
            for name,values in dict(A=a[:,j],C=c[:,j],D=c[:,j]-a[:,j],E=a[:,j]/c[:,j]).items():
                q=np.quantile(values,[.025,.975]);item[name]=dict(low=float(q[0]),high=float(q[1]),se=float(values.std(ddof=1)))
            item['covariance_AC']=float(np.cov(a[:,j],c[:,j],ddof=1)[0,1]);intervals.append(item)
        record['intervals']=intervals
    record['elapsed_seconds']=time.perf_counter()-starttime
    return record

def deposit(score,weights,n):
    position=score*(n-1);low=np.floor(position).astype(int);high=np.minimum(low+1,n-1);frac=position-low
    return np.bincount(low,weights=weights*(1-frac),minlength=n)+np.bincount(high,weights=weights*frac,minlength=n)
def noisy_auc(score,mass,posterior,n=8193):
    cases=deposit(score,mass*posterior,n);controls=deposit(score,mass*(1-posterior),n)
    cases/=cases.sum();controls/=controls.sum()
    kernel=ndtr(np.arange(-(n-1),n)/((n-1)*.05*np.sqrt(2)))
    return float(cases@fftconvolve(controls,kernel,mode='full')[n-1:2*n-1])

def truth_phase():
    from scipy.special import ndtr
    if (OUT/'truth.json').exists():raise RuntimeError('Truth exists; preserve it')
    result=dict(date=datetime.now(timezone.utc).isoformat(),preserved_sources=preserve_manifest(),
                scope='Supplied Clayton-Weibull fitted route; lognormal is a generating-law stress, not a new fitter',rows=[])
    for margin,theta in [('weibull',0.),('weibull',1.),('lognormal',1.)]:
        laws=[p for p in LAWS if ('lognormal' if p.get('family')=='lognormal' else 'weibull')==margin and p['theta']==theta]
        for gamma in [.6,.8]:
            default=table(theta,gamma,margin)
            fine=method.GaussianTable(theta,gamma,dict(method.DEFAULT_GRID,na=129,nz=1201,nx=3073),margin)
            for p in laws:
                for family in ['mixture','gaussian']:
                    sf,wf,_=method.posterior_law(p,family,gamma,fine,power=18)
                    sm,wm,_=method.posterior_law(p,family,gamma,fine,power=16)
                    sd,wd,_=method.posterior_law(p,family,gamma,default,power=18)
                    c,mu=method.posterior_auc(sf,wf);cm,_=method.posterior_auc(sm,wm)
                    # The fixed marker actually uses the default numerical posterior;
                    # its true case/control masses use the refined posterior, separately.
                    a=noisy_auc(sd,wf,sf);a_mesh=noisy_auc(sd,wf,sf,n=4097)
                    sc,wc,_=method.posterior_law(p,family,gamma,default,power=13)
                    coarse_c,_=method.posterior_auc(sc,wc)
                    row=dict(law=p['name'],key=f'{family}_{gamma:.1f}',A=a,C=c,D=c-a,E=a/c,
                             mu=mu,qmc_refinement_C=abs(c-cm),default_to_fine_C=abs(c-coarse_c),
                             marker_mesh_refinement=abs(a-a_mesh),truth_power=18,fine_grid=fine.settings)
                    result['rows'].append(row)
                    print('truth',p['name'],row['key'],round(c,8),flush=True)
            del fine;gc.collect()
    result['code_sha256']=sha(HERE/'partial.py');write(OUT/'truth.json',result)
    verify_manifest(result['preserved_sources'])

def pilot_phase(workers=6):
    if (OUT/'pilot.json').exists():raise RuntimeError('Pilot exists')
    prepare();scenarios=[]
    for i,s in enumerate(SCENARIOS[:2]):scenarios.append(dict(s,index=i,bootstrap=9))
    tasks=[(s,r,991) for s in scenarios for r in range(4)]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        rows=list(pool.map(one,tasks,chunksize=1))
    elapsed=time.perf_counter()-start
    write(OUT/'pilot.json',dict(workers=workers,wall_seconds=elapsed,rows=rows,
                               main_runtime_seconds_projection=elapsed/len(tasks)*(2*400*100/10+7*400)))
    print('Pilot',elapsed,'seconds;',sum(r['status']=='success' for r in rows),'of',len(rows),'successful',flush=True)

def freeze_phase():
    if (HERE/'CONFIG.json').exists():raise RuntimeError('Configuration exists')
    validation=json.loads((OUT/'validation.json').read_text());assert validation['passed']
    pilot=json.loads((OUT/'pilot.json').read_text());assert all(r['status']=='success' for r in pilot['rows'])
    scenarios=[dict(s,index=i,replications=400,bootstrap=99 if s['inference'] else 0) for i,s in enumerate(SCENARIOS)]
    files=['partial.py','reference.R','study.py','validate.py','PROTOCOL.md','METHOD.md']
    cfg=dict(created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,scenarios=scenarios,laws=LAWS,
             keys=KEYS,grid=method.DEFAULT_GRID,power=13,marker_error_sd=.05,
             code_hashes={p:sha(HERE/p) for p in files},truth_sha256=sha(OUT/'truth.json'),
             validation_sha256=sha(OUT/'validation.json'),pilot_sha256=sha(OUT/'pilot.json'),
             versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
             coverage_mcse_at_95=float(np.sqrt(.95*.05/400)))
    write(HERE/'CONFIG.json',cfg);print('Frozen partial-copula study',flush=True)
def verify_config(cfg):
    for name,digest in cfg['code_hashes'].items():assert sha(HERE/name)==digest,name
    for name in ['truth','validation','pilot']:assert sha(OUT/f'{name}.json')==cfg[f'{name}_sha256']

def main_phase(workers=6,resume=False):
    cfg=json.loads((HERE/'CONFIG.json').read_text());verify_config(cfg)
    verify_manifest(json.loads((OUT/'truth.json').read_text())['preserved_sources'])
    path=OUT/'replications.jsonl'
    if path.exists() and not resume:raise RuntimeError('Main exists; resume only after interruption')
    done=set()
    if path.exists():done={(r['scenario'],r['replication']) for r in map(json.loads,path.read_text().splitlines())}
    prepare();tasks=[(s,r,0) for s in cfg['scenarios'] for r in range(s['replications']) if (s['name'],r) not in done]
    with path.open('a') as f,ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,r in enumerate(pool.map(one,tasks,chunksize=1)):
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if i%40==0:f.flush();print('main',len(done)+i+1,r['scenario'],r['status'],flush=True)
    verify_manifest(json.loads((OUT/'truth.json').read_text())['preserved_sources'])

def report_phase():
    cfg=json.loads((HERE/'CONFIG.json').read_text());verify_config(cfg)
    truth=json.loads((OUT/'truth.json').read_text());targets={(r['law'],r['key']):r for r in truth['rows']}
    rows=list(map(json.loads,(OUT/'replications.jsonl').read_text().splitlines()));performance=[];diagnostics=[]
    for scenario in cfg['scenarios']:
        allrows=[r for r in rows if r['scenario']==scenario['name']];success=[r for r in allrows if r['status']=='success']
        for j,key in enumerate(KEYS):
            target=targets[LAWS[scenario['law']]['name'],key]
            for estimand in ['A','C','D','E']:
                values=np.array([r[estimand][j] for r in success]);error=values-target[estimand];n=len(values)
                eligible=[r for r in success if r['interval_eligible']];v=float(values.std(ddof=1))
                r=dict(scenario=scenario['name'],key=key,estimand=estimand,truth=target[estimand],requested=len(allrows),success=n,
                       mean=float(values.mean()),bias=float(error.mean()),bias_mcse=v/np.sqrt(n),empirical_sd=v,
                       sd_mcse=v/np.sqrt(2*(n-1)),rmse=float(np.sqrt(np.mean(error**2))),
                       rmse_mcse=float((error**2).std(ddof=1)/np.sqrt(n)/(2*np.sqrt(np.mean(error**2)))),
                       interval_requested=bool(scenario['bootstrap']),intervals=len(eligible),
                       mean_se=None,mean_width=None,coverage=None,coverage_mcse=None,coverage_all_requested=None,
                       failure_rate=1-n/len(allrows))
                if eligible:
                    intervals=[a['intervals'][j][estimand] for a in eligible]
                    coverage=np.mean([a['low']<=target[estimand]<=a['high'] for a in intervals])
                    r.update(mean_se=float(np.mean([a['se'] for a in intervals])),
                             mean_width=float(np.mean([a['high']-a['low'] for a in intervals])),coverage=float(coverage),
                             coverage_mcse=float(np.sqrt(coverage*(1-coverage)/len(eligible))),
                             coverage_all_requested=float(coverage*len(eligible)/len(allrows)))
                performance.append(r)
            diagnostics.append(dict(scenario=scenario['name'],key=key,
                                    above_ceiling_rate=float(np.mean([r['D'][j]<0 for r in success])),
                                    empirical_correlation_AC=float(np.corrcoef([r['A'][j] for r in success],[r['C'][j] for r in success])[0,1])))
    totals=dict(datasets=len(rows),point_failures=sum(r['status']!='success' for r in rows),
                bootstrap_attempts=sum(len(r['bootstrap']) for r in rows),
                bootstrap_failures=sum(sum(b['status']!='success' for b in r['bootstrap']) for r in rows),
                numerical_incidence_error_max=max(r.get('numerical_incidence_error',0) for r in rows),
                gaussian_fallbacks=sum(r.get('out_of_grid',0)+sum(b.get('out_of_grid',0) for b in r['bootstrap']) for r in rows),
                summed_worker_seconds=sum(r['elapsed_seconds'] for r in rows))
    write(OUT/'summary.json',dict(totals=totals,performance=performance,diagnostics=diagnostics))
    csvwrite(OUT/'performance.csv',performance);csvwrite(OUT/'pairing_diagnostics.csv',diagnostics)
    print('Partial study totals',totals,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['truth','pilot','freeze','main','report'])
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase=='truth':
        from scipy.special import ndtr
        truth_phase()
    elif args.phase=='pilot':pilot_phase(args.workers)
    elif args.phase=='freeze':freeze_phase()
    elif args.phase=='main':main_phase(args.workers,args.resume)
    else:report_phase()
