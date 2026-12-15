"""E15-A diagnostic: shared tie priorities, course-level linked vs raw, no model fitting."""
import pandas as pd
import numpy as np
from pathlib import Path
root=Path('data/raw/kdd2015')
src=Path('outputs/jcal/E15a')
out=src/'diagnostics'
def run():
    out.mkdir(exist_ok=True)
    base=pd.read_csv(src/'courses.csv').query("cohort=='resource_event'").set_index(['part','course','fraction'])
    dates=pd.read_csv(root/'date.csv').set_index('course_id')
    cat=pd.read_csv(root/'object.csv').groupby(['course_id','module_id']).category.agg(['first','nunique'])
    cat=cat.loc[cat['nunique']==1,'first']
    rows=[]
    for part in ['train','test']:
        regs=pd.read_csv(root/part/f'enrollment_{part}.csv').set_index('enrollment_id')
        start=pd.to_datetime(regs.course_id.map(dates['from']))
        chunks=[]
        for i,log in enumerate(pd.read_csv(root/part/f'log_{part}.csv',chunksize=300000)):
            day=(pd.to_datetime(log.time.str[:10])-log.enrollment_id.map(start)).dt.days
            x=log.loc[day.between(0,27)&log.event.isin(['access','video','problem']),['enrollment_id','event','object']].copy()
            x['course']=x.enrollment_id.map(regs.course_id)
            c=cat.reindex(pd.MultiIndex.from_arrays([x.course,x.object])).fillna('absent').to_numpy()
            x['linked']=((x.event=='access')&np.isin(c,['chapter','sequential']))|((x.event=='video')&(c=='video'))|((x.event=='problem')&np.isin(c,['problem','combinedopenended']))
            chunks.append(x.drop_duplicates())
            if i%5==0:print(part,i+1,flush=True)
        data=pd.concat(chunks,ignore_index=True).drop_duplicates()
        del chunks
        data.groupby(['course','event','linked']).agg(objects=('object','nunique'),registrations=('enrollment_id','nunique')).to_csv(out/f'{part}_objects.csv')
        for ci,(course,g) in enumerate(data.groupby('course')):
            raw=g.groupby('enrollment_id').object.nunique().sort_index()
            linked=g[g.linked].groupby('enrollment_id').object.nunique().reindex(raw.index,fill_value=0)
            a,b=raw.to_numpy(),linked.to_numpy();n=len(a)
            rng=np.random.default_rng([1502,ci,int(part=='test')])
            for f in [.1,.2,.3]:
                ref=base.loc[part,course,f];k=int(np.ceil(f*n))
                def score(t):
                    u=np.lexsort((t,a))[:k];v=np.lexsort((t,b))[:k]
                    return 1-np.intersect1d(u,v,assume_unique=True).size/k
                orig=score(np.arange(n))
                if n!=ref.n or not np.isclose(orig,ref.replacement) or (b==0).sum()!=ref.lost_all:raise ValueError(course)
                vals=[score(rng.permutation(n)) for _ in range(100)]
                cut=np.partition(b,k-1)[k-1]
                rows.append(dict(part=part,course=course,fraction=f,n=n,zero_share=(b==0).mean(),cut=cut,tie_size=(b==cut).sum(),original=orig,mean_random=np.mean(vals),p05=np.quantile(vals,.05),p95=np.quantile(vals,.95)))
    df=pd.DataFrame(rows)
    if len(df)!=234:raise ValueError('missing courses')
    df.to_csv(out/'tie_sensitivity.csv',index=False)
    print('Completed',len(df),'rows',out)
if __name__=='__main__':run()
