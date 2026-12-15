"""E25 OULAD: matched zero-query comparisons and separate paid verification."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]/'outputs/jcal'
K=['course','module','draw','level']
certs=['Marginal','Pairwise','JointBudgeted']
base=['B04','B07','B08','B09']
def check(ok,msg):
    if not ok:raise ValueError(msg)
def summarize(x,groups,out,name):
    metrics=['coverage','risk','target','target_correct','fp','fn','unknown','used','any_error']
    course=x.groupby(['module','course']+groups)[metrics].mean().reset_index()
    mod=course.groupby(['module']+groups)[metrics].mean().reset_index()
    mod.to_csv(out/(name+'_modules.csv'),index=False)
    summary=mod.groupby(groups)[metrics].mean().reset_index()
    summary.to_csv(out/(name+'.csv'),index=False)
    return summary
def main():
    out=R/'E25_complete';out.mkdir(exist_ok=True)
    files=sorted((R/'E16_24_25').glob('???_?????.csv'))
    check(len(files)==22,'course files')
    x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    x=x[x.policy!='full'].copy()
    n=pd.read_csv(R/'E16_complete/courses.csv')[['course','n','k']].drop_duplicates()
    x=x.merge(n,on='course',how='left',validate='m:1')
    check(not x.duplicated(K+['method','policy','budget']).any(),'duplicate')
    x['decided']=x.n-x.unknown
    x['any_error']=(x.fp+x.fn)>0
    x['target_correct']=x.target-x.fn/x.k
    check(np.allclose(x.decided/x.n,x.coverage) and (x.decided>0).all(),'coverage or empty decisions')
    check(np.allclose((x.fp+x.fn)/x.decided,x.risk) and np.allclose(x.target_correct,(x.inside-x.fp)/x.k),'risk or target')
    check(not x.loc[x.policy=='cert','any_error'].any(),'cert error')
    x['used']=0
    c=x[x.method.isin(certs)].copy()
    c['policy']=c.method
    b=x[x.method.isin(base)&x.policy.isin(certs)].copy()
    z=pd.concat([c,b],ignore_index=True)
    pair=z.groupby(K+['policy'])
    check(len(z)==39600 and pair.ngroups==7920 and pair.method.nunique().eq(5).all() and pair.decided.nunique().eq(1).all() and z.budget.eq(0).all(),'unmatched decisions')
    z.to_csv(out/'matched_rows.csv',index=False)
    sm=summarize(z,['level','policy','method'],out,'matched')
    grid=x[x.method.isin(base)&x.policy.isin(['20','40','60','80','100'])].copy()
    check(len(grid)==52800 and grid.budget.eq(0).all() and np.array_equal(grid.decided,np.floor(grid.n*grid.policy.astype(int)/100)),'grid')
    s=summarize(pd.concat([grid,c]),['level','policy','method'],out,'curve')

    active=pd.read_csv(R/'E13a_30_22/budget_curves.csv')
    active=active[active.method.isin(['Random','Co-visit','DAPA-Active'])].copy()
    check(len(active)==35640 and not active.duplicated(K+['method','budget']).any() and active.used.le(active.budget).all() and active.false_cert.eq(0).all(),'active grid')
    a=x[x.method=='Active'].drop(columns='used').merge(active[active.method=='DAPA-Active'][K+['budget','used','cert_rate','in_rate']],on=K+['budget'],validate='1:1')
    check(len(a)==9900 and np.allclose(a.coverage,a.cert_rate) and np.allclose(a.target,a.in_rate),'active replay')
    a.to_csv(out/'active_rows.csv',index=False)
    keys=['level','method','budget']
    active.groupby(['module']+keys)[['used','cert_rate','in_rate','false_cert']].mean().groupby(keys).mean().to_csv(out/'active_cost.csv')
    print(sm.query("level==0.5 and policy=='JointBudgeted'").to_string(index=False))
    print('E25 complete',out)
if __name__=='__main__':main()

