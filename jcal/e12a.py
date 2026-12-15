"""E12a point and ranking baselines. Same scenario seeds as E11."""
import argparse,time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
from dapa.data import load_panel
from dapa.provenance import SplitSimulator,Recovery
from .e09 import CACHE,OUT

def ranks(x):
    return x.argsort(kind='stable').argsort()

def run(draws):
    dest=OUT.parent/f'E12a_{draws}'
    dest.mkdir(exist_ok=True)
    files=[]
    for idx,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation',sort=True)):
        panel,events,_=load_panel(CACHE,meta,'56d','exposed')
        assert panel.index.is_monotonic_increasing
        for mid,mech in enumerate(['balanced','stochastic','day_routing']):
            file=dest/f'{course}_{mech}.csv'
            files.append(file)
            if file.exists() and len(pd.read_csv(file))==25*draws:continue
            sim=SplitSimulator(panel,events,mech,np.random.default_rng([2026121503,idx,mid]))
            truth=sim.base.tocsr().getnnz(axis=1)
            tr=ranks(truth)
            k=int(np.ceil(len(tr)*.2))
            rows=[]
            for draw in range(draws):
                seed=int(np.random.SeedSequence([2026121503,idx,draw]).generate_state(1)[0])
                rng=np.random.default_rng(seed)
                obs,key=sim.project(rng.choice(sim.eligible,int(np.ceil(.25*len(sim.eligible))),replace=False),rng)
                rec=Recovery(obs)
                raw=rec.raw
                z=(raw-raw.mean())/(raw.std() or 1)
                for level in [0,.25,.5,.75,1]:
                    b=rec.bounds(key[:int(np.floor(level*len(key)+.5))],obs.visits.shape[1]//2,fully_mapped=level==1)
                    for method,x in [('B01',raw),('B02',z),('B03',rec.type_breadth),('B04',b.estimate),('B05',(b.binary_low+b.estimate)/2)]:
                        r=ranks(x)
                        tp=int(((r<k)&(tr<k)).sum())
                        err=x.astype(float)-truth if method not in ('B02','B03') else np.array([np.nan])
                        if level==1 and method in ('B04','B05'): assert np.array_equal(x,truth)
                        rows.append(dict(course=course,module=course[:3],mechanism=mech,draw=draw,seed=seed,
                            disclosure=level,method=method,mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),
                            bias=err.mean(),spearman=spearmanr(x,truth).statistic,kendall=kendalltau(x,truth).statistic,
                            p95_move=np.quantile(abs(r-tr),.95),jaccard=tp/(2*k-tp),precision=tp/k,recall=tp/k,
                            replacement=1-tp/k,wrong_in=k-tp))
            pd.DataFrame(rows).to_csv(file.with_suffix('.tmp'),index=False)
            file.with_suffix('.tmp').replace(file)
            print(f'[{len(files)}/66]',course,mech,flush=True)
    x=pd.concat([pd.read_csv(f) for f in files])
    keys=['mechanism','disclosure','method']
    assert len(x)==66*draws*25 and not x.duplicated(['course','draw']+keys).any()
    check=pd.read_parquet(OUT.parent/'oulad_30'/'paired.parquet').query('fraction==0.2 and draw<@draws').copy()
    check['course']=check.presentation
    check['method']=check.method.map({'Verified':'B04','Visible':'B01'})
    pair=x.merge(check.dropna(subset=['method']),on=['course','draw','seed']+keys,validate='1:1')
    assert len(pair)==66*draws*10 and np.allclose(pair.mae_x,pair.mae_y) and (pair.wrong_in_x==pair.wrong_in_y).all()
    m=x.drop(columns=['draw','seed','course']).groupby(['module']+keys).mean()
    m.to_csv(dest/'module.csv')
    m.groupby(keys).mean().to_csv(dest/'summary.csv')
    print('Completed',len(x),'rows',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--draws',type=int,choices=[1,30],default=30)
    run(p.parse_args().draws)
