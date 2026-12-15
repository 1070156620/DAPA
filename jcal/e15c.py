"""E15-C shared certification and point baselines on catalogue-linked KDD resources. No outcome labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .e09 import OUT
from dapa.provenance import SplitSimulator,Recovery,rank_bounds

ROOT=Path('data/raw/kdd2015')
AUD=OUT.parent/'E15a'
SPECIAL='81UZtt1JJwBFYMj5u38WNKCSVA4IJSDv'
def check(ok,msg):
    if not ok:raise ValueError(msg)

import json
from .e11 import evaluate
from .e12b import features,maps

def run(smoke):
    dest=OUT.parent/('E15c_smoke' if smoke else 'E15c')
    dest.mkdir(exist_ok=True)
    cfg=[json.loads((OUT.parent/'E12b_30'/(x*3+'.json')).read_text()) for x in 'ABCDEFG']
    prob=np.mean([c['prob'] for c in cfg],axis=0)
    threshold=float(np.mean([c['threshold'] for c in cfg]))
    frozen=json.dumps(dict(prob=prob.tolist(),threshold=threshold))
    config=dest/'frozen.json'
    if config.exists():check(config.read_text()==frozen,'changed parameters')
    config.write_text(frozen)
    dates=pd.read_csv(ROOT/'date.csv').set_index('course_id')
    catalog=pd.read_csv(ROOT/'object.csv').groupby(['course_id','module_id']).category.agg(['first','nunique'])
    cat=catalog.loc[catalog['nunique']==1,'first']
    audit=pd.read_csv(AUD/'courses.csv').query("cohort=='resource_event' and fraction==0.2").set_index(['part','course'])
    draws=1 if smoke else 30
    files=[]
    for pid,part in enumerate(['train','test']):
        regs=pd.read_csv(ROOT/part/f'enrollment_{part}.csv').set_index('enrollment_id')
        starts=pd.to_datetime(regs.course_id.map(dates['from']))
        chunks=[];users=set()
        for x in pd.read_csv(ROOT/part/f'log_{part}.csv',chunksize=300000):
            x=x[x.event.isin(['access','video','problem'])].copy()
            x['day']=(pd.to_datetime(x.time.str[:10])-x.enrollment_id.map(starts)).dt.days
            x=x[x.day.between(0,27)].copy()
            users.update(x.enrollment_id)
            x['course']=x.enrollment_id.map(regs.course_id)
            x['type']=cat.reindex(pd.MultiIndex.from_arrays([x.course,x.object])).to_numpy()
            ok=(x.event.eq('access')&x.type.isin(['chapter','sequential']))|(x.event.eq('video')&x.type.eq('video'))|(x.event.eq('problem')&x.type.isin(['problem','combinedopenended']))
            keys=['course','enrollment_id','object','type','day']
            chunks.append(x[ok].groupby(keys).size().rename('clicks').reset_index())
        data=pd.concat(chunks).groupby(keys).clicks.sum().reset_index().rename(columns={'enrollment_id':'user','object':'original'})
        del chunks
        for ci,(course,meta) in enumerate(regs[regs.index.isin(users)].groupby('course_id')):
            if smoke and ci!=0 and course!=SPECIAL:continue
            f=dest/f'{part}_{course}.csv';files.append(f)
            if f.exists() and len(pd.read_csv(f))==draws*10:continue
            prior=pd.read_csv(OUT.parent/'E15b'/f.name).query('split==25 and level==50 and fraction==20').set_index(['mechanism','draw'])
            panel=meta.sort_index();e=data[data.course==course];n=len(panel);rows=[]
            for mid,mech in enumerate(['balanced','stochastic']):
                sim=SplitSimulator(panel,e,mech,np.random.default_rng([15030,pid,ci,mid]))
                y=sim.base.tocsr().getnnz(axis=1)
                prev=audit.loc[part,course]
                check(n==prev.n and (y==0).sum()==prev.zero_linked and np.isclose(y.mean(),prev.linked_mean),course)
                check(len(sim.eligible)>0,'no eligible resources '+course)
                rank=rank_bounds(y,y)[0]
                for d in range(draws):
                    rng=np.random.default_rng([15031,pid,ci,d])
                    order=rng.permutation(sim.eligible)
                    for split in [10,25]:
                        obs,key=sim.project(order[:int(np.ceil(len(order)*split/100))],rng)
                    known=key[:(len(key)+1)//2]
                    b=Recovery(obs).bounds(known,len(obs.types)//2)
                    k=int(np.ceil(n*.2));ref=rank<=k
                    states,status=evaluate(obs,b,ref)
                    record=dict(part=part,course=course,special=course==SPECIAL,mechanism=mech,draw=d,status=status,n=n)
                    for name in ['Marginal','Original','Pairwise','JointBudgeted']:
                        v=states[name].to_numpy()
                        check(not ((v>0)&~ref | (v<0)&ref).any(),'false certificate')
                        record[name]=np.mean(v!=0)
                        record[name+'_target']=np.mean(v[ref]>0)
                    prev=prior.loc[mech,d]
                    check(np.isclose(prev.cert,record['Marginal']) and np.isclose(prev.target,record['Marginal_target']),'certificate mismatch')
                    A,B,J,Z=features(obs)
                    keep=b.unknown_columns[A]&b.unknown_columns[B]
                    a,h,j,p=A[keep],B[keep],J[keep],prob[Z[keep]]
                    for method in ['Upper','B06','B07','B08','B09']:
                        if method=='Upper':x=b.estimate
                        else:
                            scores=[]
                            for ids in maps(method,a,h,j,p,threshold,np.random.default_rng([15032,pid,ci,mid,d])):
                                v=obs.visits
                                loss=np.asarray(v[:,a[ids]].multiply(v[:,h[ids]]).sum(1)).ravel()
                                scores.append(b.estimate-loss)
                            x=np.mean(scores,axis=0)
                        check(((x>=b.binary_low)&(x<=b.estimate)).all(),'bounds')
                        selected=np.argsort(x,kind='stable')[:k]
                        mae=np.mean(abs(x-y));rep=np.sum(~ref[selected])/k
                        if method=='Upper':
                            check(np.isclose(mae,prev.mae) and np.isclose(rep,prev.replacement),'replay mismatch')
                        rows.append(dict(record,method=method,mae=mae,replacement=rep))
                print(part,ci+1,mech,len(rows),flush=True)
            pd.DataFrame(rows).to_csv(f.with_suffix('.tmp'),index=False)
            f.with_suffix('.tmp').replace(f)
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    check(len(files)==(4 if smoke else 78) and len(df)==len(files)*10*draws and not df.duplicated(['part','course','mechanism','draw','method']).any(),'incomplete')
    for name,g in [('all',df),('other',df[~df.special]),('special',df[df.special])]:
        g.groupby(['part','mechanism','method']).mean(numeric_only=True).to_csv(dest/(name+'.csv'))
    print('Completed',len(df),dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args().smoke)

