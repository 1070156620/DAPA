"""E15-A: course-level resource support and selection audit, no model fitting."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np

root=Path('data/raw/kdd2015')
prev=Path('outputs/jcal/KDD_audit')
dest=Path('outputs/jcal/E15a')
def require(cond,msg):
    if not cond:raise ValueError(msg)

def run():
    dest.mkdir(parents=True,exist_ok=True)
    hashes={}
    for line in (prev/'sha256.txt').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        hashes[Path(name)]=digest
    for name in ['date.csv','object.csv']+[f'{s}/{p}_{s}.csv' for s in ['train','test'] for p in ['log','enrollment']]:
        with (root/name).open('rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==hashes[Path(name)],name)
    dates=pd.read_csv(root/'date.csv').set_index('course_id')
    cat=pd.read_csv(root/'object.csv')
    keys=['course_id','module_id']
    group=cat.groupby(keys).category.agg(['nunique','first'])
    valid=group.loc[group['nunique']==1,'first']
    old=pd.read_csv(prev/'linkage.csv').set_index('part')
    rows=[];counts=[];overlap={}
    allowed={'access':['chapter','sequential'],'video':['video'],'problem':['problem','combinedopenended']}
    for part in ['train','test']:
        regs=pd.read_csv(root/part/f'enrollment_{part}.csv').set_index('enrollment_id')
        require(regs.index.is_unique and regs.course_id.isin(dates.index).all(),'registrations')
        overlap[part]=set(regs.username)
        starts=pd.to_datetime(regs.course_id.map(dates['from']))
        blocks=[];seen=set();events=matched=0
        for i,x in enumerate(pd.read_csv(root/part/f'log_{part}.csv',chunksize=250000)):
            uid=x.enrollment_id
            day=(pd.to_datetime(x.time.str[:10])-uid.map(starts)).dt.days
            x=x.loc[day.between(0,27)].copy()
            seen.update(x.enrollment_id)
            x['course_id']=x.enrollment_id.map(regs.course_id)
            idx=pd.MultiIndex.from_arrays([x.course_id,x.object])
            x['cat']=valid.reindex(idx).to_numpy()
            events+=len(x);matched+=x.cat.notna().sum()
            x=x[x.event.isin(allowed)].copy()
            x['ok']=False
            for ev,types in allowed.items():
                x.loc[x.event.eq(ev),'ok']=x.loc[x.event.eq(ev),'cat'].isin(types)
            x['reason']=np.select([x.ok,x.cat.notna(),x.object.isin(cat.module_id)],['linked','type_conflict','other_course_or_ambiguous'],default='absent')
            counts.append(x.groupby(['course_id','event','reason']).size().rename('events').reset_index().assign(part=part))
            blocks.append(x[['enrollment_id','object','ok']].drop_duplicates())
            if i%5==0:print(part,'chunks',i+1,flush=True)
        require(events==old.loc[part,'window_events'] and matched==old.loc[part,'window_matched'],'window mismatch')
        pairs=pd.concat(blocks,ignore_index=True).drop_duplicates()
        raw=pairs.groupby('enrollment_id').object.nunique()
        linked=pairs[pairs.ok].groupby('enrollment_id').object.nunique()
        for c,sub in regs.sort_index().groupby('course_id'):
            a=raw.reindex(sub.index,fill_value=0).to_numpy()
            b=linked.reindex(sub.index,fill_value=0).to_numpy()
            require((b<=a).all(),'invalid coverage')
            for cohort,keep in [('all',np.ones(len(a),bool)),('any_event',sub.index.isin(seen)),('resource_event',a>0)]:
                left,right=a[keep],b[keep];n=len(left)
                for frac in [.1,.2,.3]:
                    k=int(np.ceil(frac*n))
                    ra=np.argsort(left,kind='stable');rb=np.argsort(right,kind='stable')
                    rows.append(dict(part=part,course=c,cohort=cohort,fraction=frac,n=n,zero_linked=int((right==0).sum()),
                        lost_all=int(((left>0)&(right==0)).sum()),changed=int((left!=right).sum()),
                        raw_mean=left.mean() if n else None,linked_mean=right.mean() if n else None,
                        replacement=1-len(np.intersect1d(ra[:k],rb[:k]))/k if k else None,
                        tied_at_cut=bool(0<k<n and right[rb[k-1]]==right[rb[k]])))
        del blocks,pairs
    df=pd.DataFrame(rows)
    require(len(df)==2*39*3*3,'course count')
    df.to_csv(dest/'courses.csv',index=False)
    pd.concat(counts).groupby(['part','course_id','event','reason']).events.sum().to_csv(dest/'events.csv')
    df.groupby(['part','cohort','fraction']).agg(registrations=('n','sum'),zero_linked=('zero_linked','sum'),lost_all=('lost_all','sum'),changed=('changed','sum'),mean_replacement=('replacement','mean'),tied_courses=('tied_at_cut','sum')).to_csv(dest/'summary.csv')
    (dest/'audit.json').write_text(json.dumps(dict(shared_users=len(overlap['train']&overlap['test']),window_days=28,events=allowed,tie_break='enrollment_id',license='unverified',external_validation='pending'),indent=2))
    print('Completed E15-A:',len(df),'rows',dest)

if __name__=='__main__':run()
