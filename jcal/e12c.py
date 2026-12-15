"""E12-C paired certificate audit. I3/I4 controlled information reported separately."""
import argparse,json
import pandas as pd
import numpy as np
from .e09 import OUT
from dapa.provenance import rank_bounds
from .e12a import ranks

root=OUT.parent
def check(ok,msg):
    if not ok: raise ValueError(msg)
def run(draws):
    dest=root/f'E12c_{draws}'
    dest.mkdir(exist_ok=True)
    sources=sorted((root/'E11_30').glob('*.parquet'))
    check(len(sources)==66,'missing E11 files')
    rows=[]
    for num,f in enumerate(sources,1):
        course,mech=f.stem[:9],f.stem[10:]
        x=pd.read_parquet(f,filters=[('draw','<',draws)])
        groups=x.groupby(['draw','level'])
        check(groups.ngroups==draws*5,f)
        for (draw,level),g in groups:
            if level==0 and mech!='day_routing':
                h=pd.read_parquet(root/'E10_30'/f'{f.stem}_{draw:02}.parquet',filters=[('condition','in',['I2','I3','I4'])]).groupby(['level','condition'])
            g=g.sort_values('row')
            n=len(g); k=int(np.ceil(n*.2))
            ref=g.reference.to_numpy(bool)
            check(ref.sum()==k and np.array_equal(g.row,np.arange(n)),f)
            states={b:g[c].to_numpy() for b,c in [('B10','Marginal'),('B11','Original'),('Pairwise','Pairwise'),('B13','JointBudgeted')]}
            def classify(l,u):
                return np.where(u<=k,1,np.where(l>k,-1,0))
            for method,prefix in [('Pairwise','pair'),('B13','joint')]:
                check(np.array_equal(states[method],classify(g[prefix+'_low'],g[prefix+'_high'])),f)
            if mech!='day_routing':
                for cond in ['I2','I3','I4']:
                    sub=h.get_group((level,cond)).sort_values('learner_row')
                    check(np.array_equal(sub.learner_row,g.row) and np.array_equal(ranks(sub.reference.to_numpy())<k,ref),f)
                    z=classify(*rank_bounds(sub.lower.to_numpy(),sub.upper.to_numpy()))
                    if cond=='I2':check(np.array_equal(z,states['B10']),f)
                    states['B12_'+cond]=z
            for a,b in [('B10','B11'),('B11','Pairwise'),('Pairwise','B13'),('B10','B12_I3'),('B12_I3','B12_I4')]:
                if b in states:check(np.all((states[a]==0)|(states[a]==states[b])),(f,a,b))
            for method,z in states.items():
                inside=z==1;outside=z==-1
                bad=int((inside&~ref).sum()+(outside&ref).sum())
                check(not bad and np.isin(z,[-1,0,1]).all(),(f,method))
                rows.append(dict(course=course,module=course[:3],mechanism=mech,draw=draw,disclosure=level,method=method,
                    cert_rate=(z!=0).mean(),in_rate=inside.sum()/k,out_rate=outside.sum()/(n-k),
                    unresolved=(z==0).mean(),false_cert=bad,certified=int((z!=0).sum()),
                    delta_pp_vs_B10=100*((z!=0).mean()-(states['B10']!=0).mean()),
                    extra_in_vs_B10=int(inside.sum()-(states['B10']==1).sum())))
        print(f'[{num}/66]',f.stem,flush=True)
    df=pd.DataFrame(rows)
    key=['course','mechanism','draw','disclosure','method']
    check(len(df)==1980*draws and not df.duplicated(key).any(),'incomplete')
    base=pd.read_csv(root/'E11_30/metrics.csv').query('draw<@draws').copy()
    base.method=base.method.replace({'Marginal':'B10','Original':'B11','JointBudgeted':'B13'})
    match=df.merge(base,on=key,validate='1:1')
    check(len(match)==1320*draws and all(np.allclose(match[a+'_x'],match[a+'_y']) for a in ['cert_rate','in_rate','out_rate']),'E11 mismatch')
    df.to_csv(dest/'E12_certification_comparison.csv',index=False)
    m=df.drop(columns=['course','draw']).groupby(['module','mechanism','disclosure','method']).mean()
    m.to_csv(dest/'module.csv')
    m=m.reset_index()
    for name,subset in [('same_information',m[m.method.isin(['B10','B11','Pairwise','B13'])]),('controlled_graph',m[m.method.str.startswith('B12')])]:
        subset.groupby(['disclosure','method']).mean(numeric_only=True).to_csv(dest/(name+'.csv'))
    print('Completed',len(df),'rows',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws',type=int,choices=[1,30],default=30)
    run(parser.parse_args().draws)
