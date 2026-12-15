"""E16: matched OULAD decisions. No training, no individual exports."""
from pathlib import Path
import numpy as np
import pandas as pd
from .e09 import CACHE, OUT
from dapa.data import load_panel
from dapa.provenance import SplitSimulator

def check(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    root=OUT.parent
    st=pd.read_csv(root/'E23/structure.csv').sort_values(['concentration','course'])
    cases=st.iloc[[0,-1]][['course','concentration','catalog','accessed','types']]
    regs=pd.read_csv(CACHE/'enrollments.csv')
    rows=[]
    for course,meta in regs.groupby('presentation'):
        panel,e,_=load_panel(CACHE,meta,'56d','exposed')
        y=SplitSimulator(panel,e,'balanced',np.random.default_rng(0)).base.tocsr().getnnz(axis=1)
        n=len(panel);k=int(np.ceil(.2*n))
        ref=np.argsort(y,kind='stable')[:k]
        wd=panel.final_result.eq('Withdrawn').to_numpy()
        check(panel.final_result.notna().all(),course)
        x=pd.read_csv(root/'E16_24_25'/f'{course}.csv')
        x=x[x.policy.isin(['cert','full'])].copy()
        keys=['draw','level','method','budget']
        expected={(d,l,m,0) for d in range(30) for l in [0,.25,.5,.75] for m in ['B04','B06','B07','B08','B09','Marginal','Pairwise','JointBudgeted']}
        expected.update((d,l,'Active',b) for d in range(30) for l in [0,.25,.5] for b in [10,25,50,100,200])
        check(len(x)==len(expected) and set(map(tuple,x[keys].values))==expected and x.course.eq(course).all(),course+' grid')
        x['n']=n;x['k']=k
        x['tp']=x.inside-x.fp
        x['pending_target']=k-x.tp-x.fn
        x['pending_other']=x.unknown-x.pending_target
        x['correct_target_share']=x.tp/k
        x['reference_withdrawal']=wd[ref].mean()
        x['other_withdrawal']=(wd.sum()-wd[ref].sum())/(n-k)
        x['listed_withdrawal']=x.withdrawn_in/x.inside.replace(0,np.nan)
        full=x.policy.eq('full')
        check((x.loc[full,'inside']==k).all() and (x.loc[full,'unknown']==0).all(),'fixed size')
        check((x.loc[~full,['fp','fn']]==0).all().all(),'false certificate')
        check(x[['tp','pending_target','pending_other']].ge(0).all().all() and x.withdrawn_in.le(x.inside).all(),'counts')
        check(np.allclose(x.coverage,1-x.unknown/n) and np.allclose(x.target,(x.tp+x.fn)/k),'denominator')
        x['replacement']=(x.fp/k).where(full)
        rows.append(x)
        print(course,len(x),flush=True)
    d=pd.concat(rows,ignore_index=True)
    check(d.course.nunique()==22 and d.module.nunique()==7,'course count')
    dest=root/'E16_complete';dest.mkdir(exist_ok=True)
    keys=['policy','level','method','budget']
    metrics=['n','k','inside','fp','fn','unknown','pending_target','pending_other','coverage','correct_target_share','replacement','withdrawn_in','listed_withdrawal','reference_withdrawal','other_withdrawal']
    d[['course','module','draw']+keys+metrics].to_csv(dest/'paired.csv',index=False)
    c=d.groupby(['course','module']+keys)[metrics].mean().reset_index()
    c.to_csv(dest/'courses.csv',index=False)
    c.merge(cases,on='course',validate='many_to_one').to_csv(dest/'cases.csv',index=False)
    mod=c.groupby(['module']+keys)[metrics].mean().reset_index()
    mod.to_csv(dest/'modules.csv',index=False)
    mod.groupby(keys)[metrics].mean().to_csv(dest/'summary.csv')
    e6=pd.read_csv(root.parent/'dapa_advanced_main/E6_course_criterion.csv')
    e6=e6.query("window=='56d' and cohort=='exposed' and score=='unique_resources'").rename(columns={'presentation':'course'})
    ref=c[['course','n','k','reference_withdrawal','other_withdrawal']].drop_duplicates()
    check(set(e6.course)==set(ref.course) and len(ref)==22,'E6 coverage')
    e6.merge(ref,on='course',validate='many_to_one',suffixes=('_E6','_E16')).to_csv(dest/'outcomes.csv',index=False)
    print('E16 complete',len(d),dest)
if __name__=='__main__':main()
