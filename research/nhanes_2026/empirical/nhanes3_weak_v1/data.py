"""Official fixed-width NHANES III reader and counts-only feasibility audit."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ADULT=dict(SEQN=(0,5),HSAGEIR=(17,19),HSAGEU=(19,20),SDPPHASE=(41,42),SDPPSU6=(42,43),SDPSTRA6=(43,45),WTPFQX6=(51,60))
MORT=dict(SEQN=(0,6),ELIGSTAT=(14,15),MORTSTAT=(15,16),UCOD_LEADING=(16,19),PERMTH_INT=(42,45))
def read():
    a=pd.read_fwf(HERE/'raw/adult.dat',colspecs=list(ADULT.values()),names=list(ADULT),na_values=['.'])
    m=pd.read_fwf(HERE/'raw/NHANES_III_MORT_2019_PUBLIC.dat',colspecs=list(MORT.values()),names=list(MORT),na_values=['.'])
    assert a.SEQN.is_unique and m.SEQN.is_unique and set(a.SEQN)<=set(m.SEQN)
    f=a.merge(m,on='SEQN',validate='one_to_one');assert len(f)==20050 and np.all(f.HSAGEU==2)
    assert set(f.SDPPHASE)=={1,2} and set(f.SDPPSU6)=={1,2} and f.SDPSTRA6.nunique()==49
    assert np.all(np.isfinite(f.WTPFQX6)) and np.all(f.WTPFQX6>0)
    assert set(f.ELIGSTAT.dropna())<={1,2,3} and set(f.MORTSTAT.dropna())<={0,1} and set(f.UCOD_LEADING.dropna())<=set(range(1,11))
    return f.rename(columns=dict(HSAGEIR='age',SDPPHASE='phase',SDPPSU6='psu',SDPSTRA6='stratum',WTPFQX6='weight',ELIGSTAT='eligibility',MORTSTAT='vital',UCOD_LEADING='recorded_cause',PERMTH_INT='recorded_month'))
def frame(horizon=276,assignment=None):
    f=read();age=f.age.to_numpy();month=f.recorded_month.to_numpy();vital=f.vital.to_numpy();cause=f.recorded_cause.to_numpy()
    base=(age>=40)&(age<=79)&(f.eligibility.to_numpy()==1)&np.isfinite(month)&np.isin(vital,[0,1])
    if np.any(base&(vital==0)&(month<=horizon)):raise ValueError('incomplete_living_support')
    early=(vital==1)&(month<=horizon);domain=base&((~early|np.isfinite(cause)) if assignment is None else True)
    primary=early&np.isin(cause,[1,5]);competing=early&np.isfinite(cause)&~np.isin(cause,[1,5])
    if assignment=='primary':primary|=early&~np.isfinite(cause)
    elif assignment=='competing':competing|=early&~np.isfinite(cause)
    event=np.where(primary,1,np.where(competing,2,0));safe=np.where(event==0,np.maximum(month,horizon+1),month)
    return pd.DataFrame(dict(age=age,phase=f.phase,month=safe,cause=event,weight=f.weight,stratum=f.stratum,psu=f.psu,domain=domain,living=vital==0,raw_month=month))
def feasibility():
    f=read();base=f.age.between(40,79);eligible=base&(f.eligibility==1)&f.recorded_month.notna()&f.vital.isin([0,1]);rows=[]
    for lower in [40,65,70]:
        for h in [120,180,276,277]:
            d=frame(h);g=d.loc[d.domain&(d.age>=lower)]
            w=g.weight.to_numpy();p=(g.cause==1).to_numpy();c=(g.cause==2).to_numpy()
            rows.append(dict(lower=lower,horizon=h,n=len(g),primary=int(p.sum()),competing=int(c.sum()),F1=float(w@p/w.sum()),F2=float(w@c/w.sum()),living_min=float(g.loc[g.living,'raw_month'].min())))
    counts=[];d=frame();g=d.loc[d.domain]
    for phase in [1,2]:
        for lo,hi in zip([0,24,60,120,180,240],[24,60,120,180,240,277]):
            v=g.loc[(g.phase==phase)&g.month.between(lo,hi-1)]
            counts.append(dict(phase=phase,start=lo,end_exclusive=hi,primary=int((v.cause==1).sum()),competing=int((v.cause==2).sum())))
    result=dict(raw_adults=len(f),age40_79=int(base.sum()),eligible_valid=int(eligible.sum()),unknown_cause_by276=int((eligible&(f.vital==1)&(f.recorded_month<=276)&f.recorded_cause.isna()).sum()),units=f[['stratum','psu']].drop_duplicates().sort_values(['stratum','psu']).to_numpy().tolist(),rows=rows,baseline_cell_counts=counts)
    out=HERE/'outputs';out.mkdir(exist_ok=True);(out/'FEASIBILITY.json').write_text(json.dumps(result,indent=2)+'\n');f.to_csv(out/'joined.csv',index=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':feasibility()
