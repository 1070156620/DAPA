"""Audit saved E19 scenarios; do not rerun simulations."""
from pathlib import Path
import pandas as pd
import numpy as np

def check(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    root=Path(__file__).resolve().parents[1]/'outputs'/'jcal'
    x=pd.read_csv(root/'E19'/'paired.csv')
    levels=dict(clean=[0],missing=[10,25,50],mistyped=[5,10,20],wrong_pair=[1,5,10],omitted=[5,10,20],density=[1,2,4],abstain=[10,25],mixed=[10])
    courses=sorted(x.course.unique())
    expected={(c,d,m,l) for c in courses for d in range(30) for m,ls in levels.items() for l in ls}
    keys=['course','draw','kind','level']
    check(len(courses)==22 and len(x)==len(expected) and set(map(tuple,x[keys].values))==expected,'grid')
    check(not x.isna().any().any() and x.feasible.dtype==bool,'missing or bad flags')
    sizes={}
    for c in courses:
        a=pd.read_parquet(root/'E13a_30_22'/f'{c}_00.parquet',columns=['n','k'])
        check(a.n.nunique()==1 and a.k.nunique()==1,'cohort')
        sizes[c]=int(a.n.iloc[0])
        check(int(a.k.iloc[0])==int(np.ceil(.2*sizes[c])),'cutoff')
    x['n']=x.course.map(sizes)
    for col,den,name in [('cert',x.n,'decided'),('coverage',x.n,'covered'),('target',np.ceil(.2*x.n),'correct_inside')]:
        v=x[col]*den
        check(x[col].between(0,1).all() and np.allclose(v,v.round(),rtol=0,atol=1e-7),col)
        x[name]=v.round().astype(int)
    check(x.wrong.between(0,x.decided).all() and np.allclose(x.risk,x.wrong/x.decided.clip(lower=1)),'risk')
    check(((~x.feasible)|((x.wrong==0)&(x.covered==x.n))).all(),'conditional guarantee failed')
    x['affected']=x.wrong.gt(0)
    x['no_decision']=x.decided.eq(0)
    x['conditional_risk']=x.risk.mask(x.no_decision)
    x['actual_wrong_link']=x.wrong_links.gt(0)
    dest=root/'E19_audit'
    dest.mkdir(exist_ok=True)
    x.to_csv(dest/'counts.csv',index=False)
    for name,keys in [('overall',['feasible']),('conditions',['kind','level','feasible']),('module',['module','kind','level','feasible'])]:
        g=x.groupby(keys).agg(scenarios=('course','size'),affected=('affected','sum'),no_decision=('no_decision','sum'),wrong_link_scenarios=('actual_wrong_link','sum'),total=('n','sum'),decided=('decided','sum'),wrong=('wrong','sum'),covered=('covered','sum'),mean_width=('width','mean'),mean_target=('target','mean'),macro_risk=('conditional_risk','mean'))
        g['pooled_risk']=g.wrong/g.decided.replace(0,np.nan)
        g['cert_rate']=g.decided/g.total
        g['coverage']=g.covered/g.total
        g.to_csv(dest/f'{name}.csv')
        if name=='overall':print(g.to_string())
    print('E19 audit complete',len(x),dest)
if __name__=='__main__':main()
