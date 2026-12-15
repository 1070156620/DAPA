"""E12-B: module-held-out matching baselines. No latent pair budget."""
import argparse,time,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
from scipy.stats import spearmanr,kendalltau
from .e12a import CACHE,OUT,SplitSimulator,Recovery,load_panel,ranks
MECH=['balanced','stochastic','day_routing']
def project(sim,seed):
    rng=np.random.default_rng(seed)
    return sim.project(rng.choice(sim.eligible,int(np.ceil(.25*len(sim.eligible))),replace=False),rng)
def features(obs):
    V=obs.visits
    a,b=np.triu_indices(V.shape[1],1)
    ok=obs.types[a]==obs.types[b]
    a,b=a[ok],b[ok]
    n=V.getnnz(axis=0)
    both=(V.T@V).toarray()[a,b]
    big=np.maximum(n[a],n[b])
    j=both/np.maximum(1,n[a]+n[b]-both)
    ratio=np.minimum(n[a],n[b])/np.maximum(1,big)
    cell=(np.floor(j*20).astype(int)*6+np.floor(ratio*5).astype(int))*8+np.minimum(7,np.floor(np.log2(1+big)).astype(int))
    return a,b,j,cell
def labels(a,b,key,n):
    t=np.full(n,-1)
    t[key[:,0]]=key[:,1];t[key[:,1]]=key[:,0]
    return t[a]==b
def fit(data,module):
    excluded=set().union(*(set(p.index) for c,p,e in data if c[:3]==module))
    cnt=np.zeros(1008);pos=cnt.copy()
    hist=np.zeros(101);hits=hist.copy()
    for i,(c,p,e) in enumerate(data):
        if c[:3]==module:continue
        p=p[~p.index.isin(excluded)]
        assert excluded.isdisjoint(p.index)
        e=e[e.user.isin(p.index)]
        for h,m in enumerate(MECH):
            sim=SplitSimulator(p,e,m,np.random.default_rng([811,i,h]))
            for d in range(3):
                o,key=project(sim,[812,i,h,d])
                a,b,j,z=features(o)
                y=labels(a,b,key,len(o.types))
                assert y.sum()==len(key)
                r=np.floor(100*j).astype(int)
                cnt+=np.bincount(z,minlength=len(cnt));pos+=np.bincount(z[y],minlength=len(cnt))
                hist+=np.bincount(r,minlength=101);hits+=np.bincount(r[y],minlength=101)
    f=2*hits[::-1].cumsum()/(hist[::-1].cumsum()+hits.sum())
    return dict(threshold=(100-int(f.argmax()))/100,prob=((pos+pos.sum()/cnt.sum())/(cnt+1)).tolist(),excluded=len(excluded))
def greedy(a,b,order):
    taken=set();out=[]
    for i in order:
        if a[i] not in taken and b[i] not in taken:
            taken.update((a[i],b[i]));out.append(i)
    return np.asarray(out,int)
def maps(method,a,b,j,p,threshold,rng):
    if method=='B08':
        g=nx.Graph()
        for i in np.flatnonzero(p>.5):g.add_edge(a[i],b[i],weight=float(p[i]-.5),idx=i)
        yield np.array([g[u][v]['idx'] for u,v in nx.max_weight_matching(g)],int)
    elif method=='B09':
        for _ in range(20):
            yield greedy(a,b,rng.permutation(np.flatnonzero(rng.random(len(p))<p)))
    else:
        score=j if method=='B06' else p
        ids=np.flatnonzero(score>=(threshold if method=='B06' else .5))
        yield greedy(a,b,ids[np.argsort(-score[ids],kind='stable')])
def run(draws):
    dest=OUT.parent/f'E12b_{draws}'
    dest.mkdir(exist_ok=True)
    data=[(c,*load_panel(CACHE,meta,'56d','exposed')[:2]) for c,meta in pd.read_csv(CACHE/'enrollments.csv').groupby('presentation',sort=True)]
    files=[];configs={}
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for idx,(course,panel,events) in enumerate(data):
        module=course[:3]
        if module not in configs:
            print('Fitting outside',module,flush=True)
            cfg=dest/f'{module}.json'
            if cfg.exists():
                params=json.loads(cfg.read_text())
                if params['script']!=signature:raise RuntimeError('Script changed; use a new output directory')
            else:
                params=dict(fit(data,module),script=signature,development_draws=3,maps=20)
                cfg.with_suffix('.tmp').write_text(json.dumps(params))
                cfg.with_suffix('.tmp').replace(cfg)
            configs[module]=params
        params=configs[module]
        for mid,mech in enumerate(MECH):
            file=dest/f'{course}_{mech}.csv';files.append(file)
            if file.exists() and len(pd.read_csv(file))==20*draws:continue
            sim=SplitSimulator(panel,events,mech,np.random.default_rng([2026121503,idx,mid]))
            truth=sim.base.tocsr().getnnz(axis=1)
            tr=ranks(truth);k=int(np.ceil(len(tr)*.2));rows=[]
            for draw in range(draws):
                seed=int(np.random.SeedSequence([2026121503,idx,draw]).generate_state(1)[0])
                obs,key=project(sim,seed)
                rec=Recovery(obs)
                A,B,J,Z=features(obs)
                for level in [0,.25,.5,.75,1]:
                    known=key[:int(np.floor(level*len(key)+.5))]
                    bounds=rec.bounds(known,len(obs.types)//2,fully_mapped=level==1)
                    keep=bounds.unknown_columns[A]&bounds.unknown_columns[B]
                    a,b,j=A[keep],B[keep],J[keep]
                    prob=np.asarray(params['prob'])[Z[keep]]
                    y=labels(a,b,key[len(known):],len(obs.types))
                    assert y.sum()==len(key)-len(known)
                    for method in ['B06','B07','B08','B09']:
                        start=time.perf_counter()
                        scores=[];link=[]
                        for ids in maps(method,a,b,j,prob,params['threshold'],np.random.default_rng([seed,mid,int(level*100)])):
                            assert len(np.unique(np.r_[a[ids],b[ids]]))==2*len(ids)
                            s=bounds.estimate.copy()
                            if len(ids):
                                v=obs.visits
                                s-=np.asarray(v[:,a[ids]].multiply(v[:,b[ids]]).sum(1)).ravel()
                            scores.append(s)
                            hit=int(y[ids].sum());n=int(y.sum())
                            if n:link.append([hit/max(1,len(ids)),hit/n,2*hit/(n+len(ids))])
                        x=np.mean(scores,axis=0)
                        elapsed=time.perf_counter()-start
                        assert (x>=bounds.binary_low).all() and (x<=bounds.estimate).all()
                        if level==1:assert np.array_equal(x,truth)
                        lp,lr,lf=np.mean(link,axis=0) if link else [np.nan]*3
                        err=x-truth;r=ranks(x);tp=int(((r<k)&(tr<k)).sum())
                        rows.append(dict(course=course,module=module,mechanism=mech,draw=draw,seed=seed,disclosure=level,method=method,
                            link_precision=lp,link_recall=lr,link_f1=lf,mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),bias=err.mean(),
                            spearman=spearmanr(x,truth).statistic,kendall=kendalltau(x,truth).statistic,p95_move=np.quantile(abs(r-tr),.95),
                            jaccard=tp/(2*k-tp),precision=tp/k,recall=tp/k,replacement=1-tp/k,wrong_in=k-tp,matching_seconds=elapsed))
            pd.DataFrame(rows).to_csv(file.with_suffix('.tmp'),index=False)
            file.with_suffix('.tmp').replace(file)
            print(f'[{len(files)}/66]',course,mech,flush=True)
    x=pd.concat([pd.read_csv(f) for f in files])
    keys=['course','mechanism','draw','seed','disclosure']
    assert len(x)==66*draws*20 and not x.duplicated(keys+['method']).any()
    base=pd.concat([pd.read_csv(OUT.parent/'E12a_30'/f.name) for f in files])
    base=base.query("method=='B04' and draw<@draws")
    paired=x.merge(base[keys+['mae','wrong_in','jaccard']],on=keys,suffixes=('','_B04'),validate='m:1')
    assert len(paired)==len(x)
    for col in ['mae','wrong_in','jaccard']:paired[col+'_minus_B04']=paired[col]-paired[col+'_B04']
    paired.to_csv(dest/'paired.csv',index=False)
    group=['mechanism','disclosure','method']
    m=paired.drop(columns=['draw','seed','course']).groupby(['module']+group).mean()
    m.to_csv(dest/'module.csv')
    m.groupby(group).mean().to_csv(dest/'summary.csv')
    print('Completed',len(x),'rows',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--draws',type=int,choices=[1,30],default=30)
    run(p.parse_args().draws)

