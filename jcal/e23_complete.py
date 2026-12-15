"""E23 descriptive heterogeneity. OULAD courses, not independent simulation draws."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'outputs/jcal'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    out=R/'E23_complete';out.mkdir(exist_ok=True)
    s=pd.read_csv(R/'E23/structure.csv').set_index('course').drop(columns=['gain','mae'])
    res=pd.read_csv(ROOT/'data/processed/oulad/resources.csv')
    res['both_weeks']=res.week_from.notna()&res.week_to.notna()
    res['neither_week']=res.week_from.isna()&res.week_to.isna()
    meta=res.groupby('presentation').agg(resources=('id_site','size'),both_weeks=('both_weeks','mean'),neither_week=('neither_week','mean'))
    s=s.join(meta)
    check(len(s)==22 and s.index.is_unique and s.module.nunique()==7 and s.catalog.eq(s.resources).all(),'catalog mismatch')
    s['access_share']=s.accessed/s.catalog
    s['availability_verified']=False
    s.to_csv(out/'metadata.csv')
    idx=['course','draw']
    x=pd.read_csv(R/'E16_complete/paired.csv').query('level==0.5')
    x=x[(x.budget==0)|((x.method=='Active')&(x.budget==25))]
    w=x.pivot(index=idx,columns='method',values='coverage')
    t=x.pivot(index=idx,columns='method',values='correct_target_share')
    v=pd.DataFrame(index=w.index)
    v['pair_gain']=w.Pairwise-w.Marginal
    v['joint_extra']=w.JointBudgeted-w.Pairwise
    v['joint_gain']=w.JointBudgeted-w.Marginal
    v['target_gain']=t.JointBudgeted-t.Marginal
    v['active25_gain']=w.Active-w.Marginal
    v['active25_target_gain']=t.Active-t.Marginal
    v['replacement']=x[x.method=='B04'].set_index(idx).replacement
    b=pd.read_csv(R/'E12b_30/paired.csv').query("mechanism=='balanced' and disclosure==0.5 and method=='B07'").set_index(idx)
    v['mae']=b.mae_B04
    h=pd.read_csv(R/'E10_30/interval_metrics.csv').query("mechanism=='balanced' and level==0.5").pivot(index=idx,columns='condition',values='width')
    v['type_width_reduction']=h.I0-h.I1
    v['disclosure_width_reduction']=h.I1-h.I2
    check(len(v)==660 and v.index.get_level_values('draw').isin(range(30)).all() and not v.isna().any().any(),'paired grid')
    v.to_csv(out/'draws.csv')
    y=s.join(v.groupby('course').mean())
    check(not y.isna().any().any(),'course results')
    y.to_csv(out/'courses.csv')
    m=y.groupby('module').mean(numeric_only=True)
    m.to_csv(out/'modules.csv')
    factors=['catalog','types','accessed','access_share','concentration','density','iqr','boundary_ties']
    outcomes=list(v.columns)
    def rho(a):
        return a[factors+outcomes].corr(method='spearman').loc[factors,outcomes]
    rho(y).to_csv(out/'course_rho.csv')
    rho(m).to_csv(out/'module_rho.csv')
    pd.concat({u:rho(y[y.module!=u]) for u in m.index},names=['excluded_module','feature']).to_csv(out/'leave_module_out.csv')
    rows=[]
    for f in factors:
        med=y[f].median()
        for group,g in [('at_or_below',y[y[f]<=med]),('above',y[y[f]>med])]:
            rows.append(dict(feature=f,median=med,group=group,courses=len(g),modules=g.module.nunique(),**g[outcomes].mean().to_dict()))
    pd.DataFrame(rows).to_csv(out/'strata.csv',index=False)
    print(rho(y).round(4).to_string())
    print('E23 complete',len(v),'draws',len(y),'presentations',len(m),'modules',out)
if __name__=='__main__':main()
