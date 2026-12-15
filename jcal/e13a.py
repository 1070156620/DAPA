"""E13A full cohorts, conservative graph certificates, unit query cost."""
import argparse,json,time
import numpy as np,pandas as pd
from .e12b import CACHE,OUT,load_panel,SplitSimulator,project,features,Recovery,ranks
from dapa.provenance import rank_bounds
methods=['Random','Popularity','Co-visit','Interval-width','Boundary-aware','Link-uncertainty','DAPA-Active']
budgets=[0,10,25,50,100,200]

def classify(lo,hi,k):
    l,r=rank_bounds(lo,hi)
    return np.where(r<=k,1,np.where(l>k,-1,0)).astype('int8')

def trial(obs,key,ref,level,params,seed,method,base):
    a,b,p,V,deg,pop,co,t=base
    known=key[:int(np.floor(len(key)*level+.5))]
    rec=Recovery(obs)
    bounds=rec.bounds(known,len(V)//2)
    free=bounds.unknown_columns.copy()
    alive=free[a]&free[b]
    hi=bounds.estimate.copy()
    counts=bounds.unknown_by_type.copy()
    # Each unresolved edge can reduce only the coverage of its co-visitors.
    # Upper bound matching size by min(floor(vertices/2),remaining edges) per type.
    edges=counts*(counts-1)//2
    lo=bounds.binary_low.copy()
    k=int(ref.sum())
    z=classify(lo,hi,k)
    truth={tuple(sorted(e)) for e in key}
    rng=np.random.default_rng(seed)
    rejected=[set() for _ in range(len(V))]
    hits=0;start=time.perf_counter()
    q=-1;answer=-1
    for step in range(201):
        if ((z==1)&~ref).any() or ((z==-1)&ref).any():raise ValueError('false certificate')
        yield dict(step=step,cert=int((z!=0).sum()),inside=int((z==1).sum()),n=len(z),k=k,hits=hits,
                   a=int(a[q]) if step else -1,b=int(b[q]) if step else -1,answer=int(answer),
                   state=z.tobytes(),seconds=time.perf_counter()-start,exhausted=not alive.any())
        if step==200 or not alive.any():break
        capacity=np.minimum(counts//2,edges).sum(1)
        avail=np.flatnonzero(alive)
        def branch(j,yes):
            u,v=a[j],b[j];c=t[u]
            both=V[u]&V[v]
            old=np.minimum(counts[:,c]//2,edges[:,c])
            if yes:
                cnt=counts[:,c]-V[u].astype(int)-V[v]
                ed=edges[:,c]-counts[:,c]*(V[u].astype(int)+V[v])+V[u]+V[v]+both
                for node in (u,v):
                    for other in rejected[node]:
                        if free[other]:ed+=V[node]&V[other]
                h=hi-both
            else:
                cnt=counts[:,c];ed=edges[:,c]-both;h=hi
            lower=np.maximum(lo,h-np.minimum(cnt//2,ed)-(capacity-old))
            return lower,h,c,cnt,ed,classify(lower,h,k)
        if method=='Random':q=rng.choice(avail)
        else:
            if method=='Popularity':score=pop
            elif method=='Co-visit':score=co
            elif method=='Link-uncertainty':score=p*(1-p)
            else:
                weight=(hi-lo).astype(float)
                if method!='Interval-width':
                    weight=(z==0)/(1+np.minimum(abs(hi-np.partition(lo,k-1)[k-1]),abs(lo-np.partition(hi,k-1)[k-1])))
                value=np.asarray(obs.visits.T@weight).ravel()
                score=value[a]+value[b]
                if method=='DAPA-Active':
                    proxy=score*(p+1e-6)
                    ix=avail[np.argpartition(proxy[avail],-min(3,len(avail)))[-3:]]
                    def utility(j):
                        return (sum(w*np.count_nonzero(branch(j,y)[-1]) for w,y in [(p[j],True),(1-p[j],False)]),proxy[j],-j)
                    q=max(ix,key=utility)
            if method!='DAPA-Active':q=avail[np.argmax(score[avail])]
        answer=(a[q],b[q]) in truth
        lo,hi,c,cnt,ed,new=branch(q,answer)
        if ((z!=0)&(z!=new)).any():raise ValueError('revoked certificate')
        z=new;counts[:,c]=cnt;edges[:,c]=ed
        alive[q]=False
        if not answer:
            rejected[a[q]].add(b[q]); rejected[b[q]].add(a[q])
        if answer:
            hits+=1
            free[[a[q],b[q]]]=False
            alive&=free[a]&free[b]

def run(draws,limit):
    out=OUT.parent/f'E13a_{draws}_{limit}'
    out.mkdir(exist_ok=True)
    curves=[];targets=[]
    for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation',sort=True)):
        if i>=limit:break
        params=json.loads((OUT.parent/'E12b_30'/f'{course[:3]}.json').read_text())
        panel,e,_=load_panel(CACHE,meta,'56d','exposed')
        sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([2026121503,i,0]))
        ref=ranks(sim.base.tocsr().getnnz(axis=1))<int(np.ceil(.2*len(panel)))
        for d in range(draws):
            path=out/f'{course}_{d:02}.parquet'
            if not path.exists():
                seed=int(np.random.SeedSequence([2026121503,i,d]).generate_state(1)[0])
                obs,key=project(sim,seed)
                a,b,j,cell=features(obs)
                V=obs.visits.T.toarray().astype(bool)
                deg=V.sum(1)
                base=a,b,np.asarray(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],Recovery(obs).type_code
                rows=[]
                for level in [0,.25,.5]:
                    for m in methods:
                        rows.extend(dict(level=level,method=m,**r) for r in trial(obs,key,ref,level,params,seed,m,base))
                pd.DataFrame(rows).to_parquet(path.with_suffix('.tmp'),index=False)
                path.with_suffix('.tmp').replace(path)
            data=pd.read_parquet(path).drop(columns='state')
            assert data.groupby(['level','method']).ngroups==21
            for (level,m),g in data.groupby(['level','method']):
                info=dict(course=course,module=course[:3],draw=d,level=level,method=m)
                y=g.cert.to_numpy()/len(panel)
                targets.append(dict(**info,**{f'q{v}':next(iter(np.flatnonzero(y>=v/100)),np.nan) for v in [70,80,90]}))
                for budget in budgets:
                    s=min(budget,len(y)-1);r=g.iloc[s]
                    curves.append(dict(**info,budget=budget,used=s,cert_rate=y[s],in_rate=r.inside/r.k,unresolved=1-y[s],
                        gain=(r.cert-g.iloc[0].cert)/s if s else np.nan,in_gain=(r.inside-g.iloc[0].inside)/s if s else np.nan,
                        precision=r.hits/s if s else np.nan,seconds_per_query=r.seconds/s if s else np.nan,
                        auc_normalized=np.trapezoid(np.pad(y[:s+1],(0,budget-s),mode='edge'))/budget if budget else np.nan,
                        exhausted=r.exhausted,false_cert=0))
            print(f'[{i*draws+d+1}/{limit*draws}]',course,d,flush=True)
    df=pd.DataFrame(curves)
    assert len(df)==limit*draws*126
    df.to_csv(out/'budget_curves.csv',index=False)
    pd.DataFrame(targets).to_csv(out/'target_budget.csv',index=False)
    keys=['level','method','budget']
    mod=df.drop(columns=['course','draw']).groupby(['module']+keys).mean()
    mod.to_csv(out/'module.csv');mod.groupby(keys).mean().to_csv(out/'summary.csv')
    print('Completed',len(df),'rows',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--draws',type=int,choices=[1,30],default=30)
    ap.add_argument('--courses',type=int,choices=[1,22],default=22)
    args=ap.parse_args()
    run(args.draws,args.courses)

