"""E24: paired descriptive audit, no model fitting. Balanced splits only."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]/'outputs/jcal'
K=['course','module','draw','level']
M=['B04','B06','B07','B08','B09']
def check(ok,msg):
    if not ok:raise ValueError(msg)
def read(folder,pattern):
    fs=sorted((R/folder).glob(pattern))
    check(len(fs)==22,f"{folder}/{pattern}: expected 22 files, found {len(fs)}")
    return pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
def main():
    out=R/'E24_complete';out.mkdir(exist_ok=True)
    x=read('E16_24_25','???_?????.csv').query("policy=='full'").copy()
    fields=['mae','jaccard','link_f1','local','outside','target_mae','other_mae','joint']
    x=x[K+['method']+fields]
    a=read('E12a_30','???_?????_balanced.csv').query("method=='B04'")
    b=pd.read_csv(R/'E12b_30/paired.csv').query("mechanism=='balanced'")
    raw=pd.concat([a,b],ignore_index=True).rename(columns={'disclosure':'level'})
    raw=raw[raw.level<1]
    cert=pd.read_csv(R/'E11_30/metrics.csv').query("mechanism=='balanced' and disclosure<1").rename(columns={'disclosure':'level'})
    key=K+['method']
    z=x.merge(raw[key+['seed','mae','jaccard','link_f1']],on=key,how='inner',validate='1:1',suffixes=('','_src'))
    check(len(x)==len(z)==13200 and set(z.method)==set(M) and z.groupby(K).size().eq(5).all(),'grid')
    for f in ['mae','jaccard','link_f1']:
        check(np.allclose(z[f],z[f+'_src'],equal_nan=True),f+' mismatch')
    check(z[[f for f in fields if f!='link_f1']].notna().all().all(),'missing metrics')
    c=cert[cert.method=='JointBudgeted']
    z=z.merge(c[K+['seed','cert_rate']],on=K+['seed'],validate='m:1',how='left')
    check(np.allclose(z.joint,z.cert_rate),'joint certificate mismatch')
    z['target_gap']=z.target_mae-z.other_mae
    z['boundary_gap']=z.local-z.outside
    z.to_csv(out/'paired.csv',index=False)
    group=['level','method']
    cols=fields+['target_gap','boundary_gap']
    course=z.groupby(group+['course','module'])[cols].mean().reset_index()
    module=course.groupby(group+['module'])[cols].mean().reset_index()
    module.groupby(group)[cols].mean().to_csv(out/'summary.csv')
    course.to_csv(out/'courses.csv',index=False)
    module.to_csv(out/'modules.csv',index=False)
    rows=[]
    for unit,data in [('course',course),('module',module)]:
        for (level,m),g in data.groupby(group):
            for u,v in [('link_f1','mae'),('mae','jaccard'),('mae','local'),('local','jaccard'),('outside','jaccard'),('mae','joint'),('target_mae','other_mae')]:
                if m=='B04' and u=='link_f1':continue
                h=g[[u,v]].dropna()
                rho=h.rank().corr().iloc[0,1] if h.nunique().min()>1 else np.nan
                rows.append([unit,level,m,u,v,len(h),rho])
    pd.DataFrame(rows,columns=['unit','level','method','x','y','n','rho']).to_csv(out/'rho.csv',index=False)
    pairs=[]
    for i,j in combinations(M,2):
        t=z[z.method==i].set_index(K)[fields]-z[z.method==j].set_index(K)[fields]
        check(len(t)==2640 and t.mae.notna().all(),'pair mismatch')
        t=t.rename(columns=lambda col:'delta_'+col)
        t['left']=i;t['right']=j
        for f in ['mae','local','outside','target_mae']:
            e=t['delta_'+f];q=t.delta_jaccard
            valid=(e.abs()>1e-12)&(q.abs()>1e-12)
            t[f+'_comparable']=valid
            t[f+'_reversal']=valid & (e*q>0)
        pairs.append(t.reset_index())
    p=pd.concat(pairs,ignore_index=True)
    p.to_csv(out/'contrasts.csv',index=False)
    keys=['level','left','right']
    g=p.groupby(keys)
    counts=g.size().rename('total').to_frame()
    for f in ['mae','local','outside','target_mae']:
        valid=f+'_comparable';rev=f+'_reversal'
        counts[valid]=g[valid].sum();counts[rev]=g[rev].sum()
        counts[f+'_rate']=counts[rev]/counts[valid].replace(0,np.nan)
    counts.to_csv(out/'reversals.csv')
    print(counts.loc[0.5,['total','mae_comparable','mae_reversal','mae_rate']].to_string())
    print('E24 complete',len(z),len(p),out)
if __name__=='__main__':main()
