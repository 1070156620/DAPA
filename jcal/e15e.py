"""E15-E risk and coverage on catalogue-linked KDD resources. No outcome labels."""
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
from .e12a import ranks
from .e12b import features,maps

def run(smoke):
    dest=OUT.parent/('E15e_smoke' if smoke else 'E15e')
    dest.mkdir(exist_ok=True)
    cfg=[json.loads((OUT.parent/'E12b_30'/(x*3+'.json')).read_text()) for x in 'ABCDEFG']
    prob=np.mean([c['prob'] for c in cfg],axis=0)
    threshold=float(np.mean([c['threshold'] for c in cfg]))
    frozen=json.dumps(dict(prob=prob.tolist(),threshold=threshold))
    check(frozen==(OUT.parent/'E15c'/'frozen.json').read_text(),'changed E15c parameters')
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
            if f.exists() and len(pd.read_csv(f))==draws*80:continue
            C=pd.read_csv(OUT.parent/'E15c'/f.name).set_index(['mechanism','draw','method'])
            D=pd.read_csv(OUT.parent/'E15d'/f.name).query("method=='DAPA-Active'").set_index(['mechanism','draw','budget'])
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
                    def report(method,policy,num,target,fp=0,fn=0,budget=0,cost=0):
                        check(0<num<=n and 0<=target<=min(num,k),'counts')
                        rows.append(dict(part=part,course=course,special=course==SPECIAL,mechanism=mech,draw=d,
                            method=method,policy=policy,n=n,k=k,budget=budget,queries=cost,decided=num,
                            coverage=num/n,target_coverage=target/k,fp=fp,fn=fn,risk=(fp+fn)/num))
                    # C and D validated every non-abstaining certificate against ref before saving.
                    c=C.loc[mech,d,'Upper']
                    amounts={}
                    for name in ['Marginal','Pairwise','JointBudgeted']:
                        num=round(c[name]*n)
                        amounts[name]=num
                        report(name,'certificate',num,round(c[name+'_target']*k))
                    for budget in [10,25,50,100,200]:
                        r=D.loc[mech,d,budget]
                        check(r.n==n and r.k==k and r.queries<=budget,'active replay')
                        report('DAPA-Active','active',n-int(r.pending),int(r.confirmed_inside),budget=budget,cost=int(r.queries))
                    A,B,J,Z=features(obs)
                    keep=b.unknown_columns[A]&b.unknown_columns[B]
                    a,h,j,p=A[keep],B[keep],J[keep],prob[Z[keep]]
                    for m in ['B04','B07','B08','B09']:
                        scores=[]
                        v=obs.visits
                        for ids in ([[]] if m=='B04' else maps(m,a,h,j,p,threshold,np.random.default_rng([15032,pid,ci,mid,d]))):
                            x=b.estimate.copy()
                            if len(ids):
                                vv=v[:,a[ids]].multiply(v[:,h[ids]])
                                x-=np.asarray(vv.sum(1)).ravel()
                            scores.append(x)
                        x=np.mean(scores,axis=0)
                        prev=C.loc[mech,d,'Upper' if m=='B04' else m]
                        rank_x=ranks(x);decision=rank_x<k
                        check(np.isclose(prev.mae,np.mean(abs(x-y))) and np.isclose(prev.replacement,(decision&~ref).sum()/k),'score replay')
                        sx=np.sort(x);conf=abs(x-(sx[k]+sx[k-1])/2)
                        if m=='B07' and len(ids):conf/=1+np.asarray(vv@(1-p[ids])).ravel()
                        if m=='B08' and len(ids):conf=abs(rank_x-k+.5)/(1+abs(rank_x-ranks(b.estimate)))
                        if m=='B09':
                            freq=np.mean([ranks(s)<k for s in scores],axis=0)
                            decision=freq>.5;conf=abs(freq-.5)
                        order=ranks(-conf)
                        for policy,num in {**amounts,**{'grid'+str(q):n*q//100 for q in [20,40,60,80,100]}}.items():
                            take=order<num
                            report(m,policy,num,int((take&ref).sum()),int((take&decision&~ref).sum()),int((take&~decision&ref).sum()))
                print(part,ci+1,mech,len(rows),flush=True)
            pd.DataFrame(rows).to_csv(f.with_suffix('.tmp'),index=False)
            f.with_suffix('.tmp').replace(f)
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    keys=['part','course','mechanism','draw','method','policy','budget']
    check(len(files)==(4 if smoke else 78) and len(df)==len(files)*80*draws and not df.duplicated(keys).any() and not df.isna().any().any(),'incomplete')
    for name,g in [('all',df),('other',df[~df.special]),('special',df[df.special])]:
        g.groupby(['part','mechanism','method','policy','budget']).mean(numeric_only=True).to_csv(dest/(name+'.csv'))
    print('Completed',len(df),dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args().smoke)
