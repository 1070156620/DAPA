from pathlib import Path
import pandas as pd
root=Path('data/raw/kdd2015')
cats=pd.read_csv(root/'object.csv').groupby(['course_id','module_id']).category.agg(['first','nunique'])
cats=cats[cats['nunique']==1]['first']
dates=pd.read_csv(root/'date.csv').set_index('course_id')
rows=[]
for part in ['train','test']:
    regs=pd.read_csv(root/part/f'enrollment_{part}.csv').set_index('enrollment_id')
    start=pd.to_datetime(regs.course_id.map(dates['from']))
    for log in pd.read_csv(root/part/f'log_{part}.csv',chunksize=400000):
        inside=(pd.to_datetime(log.time.str[:10])-log.enrollment_id.map(start)).dt.days.between(0,27)
        y=log.loc[inside].copy()
        y['category']=cats.reindex(pd.MultiIndex.from_arrays([y.enrollment_id.map(regs.course_id),y.object])).fillna('unmatched').to_numpy()
        y['split']=part
        rows.append(y.groupby(['split','event','category']).size())
pd.concat(rows).groupby(level=[0,1,2]).sum().rename('events').to_csv('outputs/jcal/KDD_audit/event_detail.csv')
