"""E10 controlled negative disclosures and nested candidate blocks. No oracle cap."""
import argparse,time
import numpy as np
import pandas as pd
from dapa.data import load_panel
from dapa.provenance import Recovery,Observation,SplitSimulator
from .e09 import CACHE,OUT

def run(draws):
    gate=pd.read_csv(OUT/'verified_100.csv')
    if len(gate)!=5100 or gate.false_cert.any() or not gate.agreement.eq(1).all():
        raise ValueError('E09 gate failed')
    dest=OUT.parent/f'E10_{draws}'
    dest.mkdir(exist_ok=True)
    rows=[]
    enrol=pd.read_csv(CACHE/'enrollments.csv')
    for idx,(course,meta) in enumerate(enrol.groupby('presentation',sort=True)):
        panel,events,_=load_panel(CACHE,meta,'56d','exposed')
        for mid,mech in enumerate(['balanced','stochastic']):
            sim=SplitSimulator(panel,events,mech,np.random.default_rng([2026121503,idx,mid]))
            truth=sim.base.tocsr().getnnz(axis=1)
            for draw in range(draws):
                rng=np.random.default_rng(int(np.random.SeedSequence([2026121503,idx,draw]).generate_state(1)[0]))
                selected=rng.choice(sim.eligible,int(np.ceil(len(sim.eligible)*.25)),replace=False)
                obs,key=sim.project(selected,rng)
                n=len(obs.types)
                typ=Recovery(obs).type_code
                # Evaluator supplies simulated constraints only. No real metadata assumed.
                block=np.random.default_rng([2026121510,idx,draw]).integers(0,4,n)
                block[key[:,1]]=block[key[:,0]]
                codes=[np.zeros(n,int),typ,typ,2*typ+block//2,4*typ+block,typ]
                records=[]
                for level in [0,.25,.5,.75,1]:
                    prev=None
                    for name,code in zip(['I0','I1','I2','I3','I4','Oracle'],codes):
                        full=name=='Oracle' or (level==1 and name not in ('I0','I1'))
                        k=len(key) if full else (0 if name in ('I0','I1') else int(np.floor(level*len(key)+.5)))
                        start=time.perf_counter()
                        rec=Recovery(Observation(obs.visits,code.astype(str)))
                        b=rec.bounds(key[:k],n//2,fully_mapped=full)
                        lo,hi=b.binary_low,b.estimate
                        elapsed=time.perf_counter()-start
                        if ((lo>truth)|(hi<truth)).any() or (prev is not None and ((lo<prev[0])|(hi>prev[1])).any()):
                            raise ValueError((course,draw,name,level))
                        prev=lo,hi
                        w=hi-lo
                        counts=np.bincount(code[b.unknown_columns])
                        edges=int((counts*(counts-1)//2).sum())
                        left=key[k:]
                        recall=np.mean(code[left[:,0]]==code[left[:,1]]) if len(left) else np.nan
                        if len(left) and recall!=1: raise ValueError('lost true edge')
                        rows.append(dict(module=course[:3],course=course,mechanism=mech,draw=draw,level=level,condition=name,
                            width=w.mean(),median=np.median(w),p95=np.quantile(w,.95),coverage=np.mean((lo<=truth)&(truth<=hi)),
                            point=np.mean(w==0),edges=edges,recall=recall,density=edges/(counts.sum()*(counts.sum()-1)/2) if counts.sum()>1 else np.nan,seconds=elapsed))
                        records.append(pd.DataFrame(dict(level=level,condition=name,learner_row=np.arange(len(lo)),lower=lo,upper=hi,reference=truth)))
                pd.concat(records,ignore_index=True).to_parquet(dest/f'{course}_{mech}_{draw:02}.parquet',index=False)
            print(f'[{idx*2+mid+1}/44] {course} {mech}',flush=True)
    df=pd.DataFrame(rows)
    if len(df)!=44*draws*30: raise ValueError('incomplete')
    df.to_csv(dest/'interval_metrics.csv',index=False)
    keys=['mechanism','level','condition']
    m=df.drop(columns=['course','draw']).groupby(['module']+keys).mean()
    m.to_csv(dest/'module_summary.csv')
    m.groupby(keys).mean().to_csv(dest/'summary.csv')
    print('Completed',len(df),dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--draws',type=int,choices=[1,30],default=30)
    run(p.parse_args().draws)
