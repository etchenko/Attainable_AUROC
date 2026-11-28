"""Known-law, arithmetic and data-support checks before empirical fitting."""
import json
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from model import HERE,AGES,PHASES,THETA,Specification,Layout,JointLaw,ceiling_time,ceiling_mass,fast_ceiling,reference,monthly_probabilities,points
from analysis import read_frame,prepare,replications,settings,plain
from truth import cdf_ceiling

def run():
    checks=[]
    def check(name,ok,**detail):
        checks.append(dict(name=name,passed=bool(ok),**detail))
        out=HERE/'outputs/development';out.mkdir(parents=True,exist_ok=True)
        (out/'CHECKS.json').write_text(json.dumps(dict(checks=checks,passed=sum(v['passed'] for v in checks),total=len(checks)),default=plain,indent=2)+'\n')
        assert ok,(name,detail)
    for name,spec in [('primary',Specification()),('static',Specification(age_time='none')),('flexible',Specification(age_time='spline')),('centered',Specification(embedding='centered')),('common',Specification(cycle_baselines=False))]:
        layout=Layout(spec);p=np.zeros((2,layout.p));p[0,:spec.nb]=np.log(.002);p[1,:spec.nb]=np.log(.003)
        if spec.cycle_baselines:p[0,spec.intervals:spec.nb]+=np.log(.8);p[1,spec.intervals:spec.nb]+=np.log(1.15)
        else:p[:,spec.nb+4]=[np.log(.8),np.log(1.15)]
        p[:,spec.nb:spec.nb+4]=[[.2,-.1,.25,.3],[-.1,.1,.15,.2]]
        pos=spec.nb+4+int(not spec.cycle_baselines)
        if spec.age_time=='linear':p[:,pos:]=[[.2,.15,-.1,.15],[-.15,-.1,.1,.05]]
        prob=monthly_probabilities(spec,p);mass=np.linspace(.8,1.2,80);mass/=mass.sum()
        events=prob['event']*mass[:,None,None]*1e6;alive=prob['survival']*mass*1e6;stats=layout.pack(events,alive)
        value,g,H=layout.objective(p.ravel(),stats);direct=-(np.sum(events*np.log(prob['event']))+np.sum(alive*np.log(prob['survival'])))/1e6
        check(name+'_probability_mass',abs(prob['event'].sum((1,2))+prob['survival']-1).max()<1e-12)
        check(name+'_direct_monthly_likelihood',abs(value-direct)<1e-12)
        q=p.ravel()+np.linspace(-.03,.04,2*layout.p);_,g,H=layout.objective(q,stats)
        fd=approx_derivative(lambda b:np.array([layout.objective(b,stats,False)[0]]),q).ravel()
        hd=approx_derivative(lambda b:layout.objective(b,stats,False)[1],q)
        check(name+'_gradient',abs(fd-g).max()<1e-7,maximum=float(abs(fd-g).max()))
        check(name+'_Hessian',abs(hd-H).max()<1e-7,maximum=float(abs(hd-H).max()))
        fit=layout.fit(stats);pred=monthly_probabilities(spec,fit['parameters'])
        error=max(float(abs(pred['event']-prob['event']).max()),float(abs(pred['survival']-prob['survival']).max()))
        check(name+'_known_parameter_recovery',error<1e-6,maximum=error)
        for end in [120,180,276]:
            cause=layout.unpack(stats)[0];cases=cause[:,layout.cuts[:-1]<end+1,0].sum(1)
            directcases=events[:,:end+1,0].sum(1)
            check(name+f'_matched_case_count_{end}',abs(cases-directcases).max()<1e-9)
        if name=='primary':
            law=layout.law(p,stats).restrict(65)
            for end in [120,180,276]:
                selected=law.truncate(spec.edges[end+1])
                for theta in [0.,.25,1.,4.]:
                    ct=ceiling_time(selected,theta,512);cm=ceiling_mass(selected,theta,2048);rich=fast_ceiling(selected,theta,2048)
                    check(f'mixed_quadrature_{end}_{theta}',abs(ct-cm)<2e-6,maximum=abs(ct-cm))
                    check(f'phase_information_order_{end}_{theta}',ct<=rich+2e-6)
            hazards=law.hazards.copy();hazards[law.na:]=hazards[:law.na];equal=JointLaw(law.marker_age,law.cycle,law.mass,law.breaks,hazards)
            for theta in [0.,1.,4.]:check(f'equal_phase_adaptive_CDF_{theta}',abs(ceiling_time(equal,theta,1024)-cdf_ceiling(equal,theta)['C'])<1e-6)
    spec=Specification();f=read_frame(spec);data=prepare(f,spec)
    check('full_design',len(data.units)==98 and len(np.unique(data.units[:,0]))==49)
    check('support',data.counts['living_min_months']==286 and all(read_frame(s).loc[lambda v:v.domain&v.living,'raw_month'].min()>s.horizon for s,_ in settings().values()))
    rs,factors=replications(data)
    for i in [0,49,97]:
        h,j=data.units[i];v=f.copy();v.loc[v.stratum==h,'weight']*=2;v.loc[(v.stratum==h)&(v.psu==j),'weight']=0
        direct=prepare(v,spec).stats.sum(0);expected=rs[i]
        check(f'raw_record_deletion_{i}',abs(direct/direct[-160:-80].sum()-expected/expected[-160:-80].sum()).max()<1e-12)
    for name,(s,_) in settings().items():
        l=Layout(s);check(name+'_design_rank',np.linalg.matrix_rank(l.design.reshape(-1,l.p))==l.p)
    print(json.dumps(dict(passed=sum(v['passed'] for v in checks),total=len(checks))))
if __name__=='__main__':run()
