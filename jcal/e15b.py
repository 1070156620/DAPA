"""E15-B conditional recovery on catalogue-linked KDD resources. No outcome labels."""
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
def run(smoke):
    dest=OUT.parent/('E15b_smoke' if smoke else 'E15b')
    dest.mkdir(exist_ok=True)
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
            if f.exists() and len(pd.read_csv(f))==draws*90:continue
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
                    for split in [10,25,50]:
                        obs,key=sim.project(order[:int(np.ceil(len(order)*split/100))],rng)
                        rec=Recovery(obs)
                        raw_mae=np.mean(abs(rec.raw-y))
                        for level in [0,25,50,75,100]:
                            m=int(len(key)*level/100+.5)
                            b=rec.bounds(key[:m],len(obs.types)//2,fully_mapped=level==100)
                            lo,hi=b.binary_low,b.estimate
                            check(((lo<=y)&(y<=hi)).all(),'invalid interval')
                            if level==100:check(np.array_equal(lo,y) and np.array_equal(hi,y),'oracle')
                            first,last=rank_bounds(lo,hi);point=rank_bounds(hi,hi)[0]
                            for frac in [10,20,30]:
                                k=int(np.ceil(n*frac/100));ref=rank<=k
                                inside=last<=k;outside=first>k
                                check(not ((inside&~ref)|(outside&ref)).any(),'false certificate')
                                rows.append(dict(part=part,course=course,special=course==SPECIAL,mechanism=mech,draw=d,split=split,level=level,fraction=frac,n=n,zero_share=np.mean(y==0),pairs=len(key),known=m,raw_mae=raw_mae,mae=np.mean(abs(hi-y)),width=np.mean(hi-lo),point_rate=np.mean(hi==lo),replacement=np.sum((point<=k)&~ref)/k,cert=np.mean(inside|outside),target=inside[ref].mean(),false_cert=0))
            pd.DataFrame(rows).to_csv(f.with_suffix('.tmp'),index=False)
            f.with_suffix('.tmp').replace(f)
            print(part,ci+1,course,len(rows),flush=True)
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    factors=['part','mechanism','split','level','fraction']
    check((smoke or len(files)==78) and len(df)==len(files)*90*draws and not df.duplicated(factors+['course','draw']).any(),'incomplete')
    course=df.groupby(factors+['course','special']).mean(numeric_only=True).reset_index()
    course.to_csv(dest/'courses.csv',index=False)
    for name,g in [('all',course),('other',course[~course.special]),('special',course[course.special])]:
        g.groupby(factors).mean(numeric_only=True).to_csv(dest/(name+'.csv'))
    print('Completed',len(df),'rows',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args().smoke)
