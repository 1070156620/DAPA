from .e12b import *
root=OUT.parent
dest=root/'E16_24_25'
dest.mkdir(exist_ok=True)
for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
    file=dest/f'{course}.csv'
    if file.exists():continue
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([2026121503,i,0]))
    truth=sim.base.tocsr().getnnz(axis=1)
    n=len(panel);k=int(np.ceil(.2*n));tr=ranks(truth);ref=tr<k
    band=abs(tr+.5-k)<=.05*n
    wd=(panel.final_result=='Withdrawn').to_numpy()
    params=json.loads((root/'E12b_30'/f'{course[:3]}.json').read_text())
    cert=pd.read_parquet(root/'E11_30'/f'{course}_balanced.parquet').groupby(['draw','level'])
    old=pd.read_csv(root/'E12b_30'/f'{course}_balanced.csv').set_index(['draw','disclosure','method'])
    rows=[]
    for draw in range(30):
        seed=int(np.random.SeedSequence([2026121503,i,draw]).generate_state(1)[0])
        obs,key=project(sim,seed);rec=Recovery(obs);A,B,J,Z=features(obs)
        active=pd.read_parquet(root/'E13a_30_22'/f'{course}_{draw:02}.parquet',filters=[('method','==','DAPA-Active'),('step','in',[10,25,50,100,200])])
        for level in [0,.25,.5,.75]:
            def report(name,decision,take,policy,budget=0,**metrics):
                fp=(decision&take&~ref).sum();fn=(~decision&take&ref).sum()
                rows.append(dict(course=course,module=course[:3],draw=draw,level=level,method=name,policy=policy,budget=budget,
                    coverage=take.mean(),target=take[ref].mean(),risk=(fp+fn)/take.sum() if take.any() else np.nan,
                    fp=fp,fn=fn,unknown=n-take.sum(),withdrawn_in=(decision&take&wd).sum(),inside=(decision&take).sum(),**metrics))
            g=cert.get_group((draw,level)).sort_values('row')
            assert np.array_equal(g.reference,ref)
            amounts={}
            for name in ['Marginal','Pairwise','JointBudgeted']:
                z=g[name].to_numpy()
                amounts[name]=np.count_nonzero(z)
                report(name,z==1,z!=0,'cert')
            for r in active[active.level==level].itertuples():
                z=np.frombuffer(r.state,np.int8)
                report('Active',z==1,z!=0,'cert',r.step)
            bounds=rec.bounds(key[:int(np.floor(level*len(key)+.5))],len(obs.types)//2)
            keep=bounds.unknown_columns[A]&bounds.unknown_columns[B]
            a,b,j=A[keep],B[keep],J[keep]
            p=np.asarray(params['prob'])[Z[keep]]
            for m in ['B04','B06','B07','B08','B09']:
                scores=[]
                for ids in ([[]] if m=='B04' else maps(m,a,b,j,p,params['threshold'],np.random.default_rng([seed,0,int(level*100)]))):
                    s=bounds.estimate.copy()
                    if len(ids):
                        vv=obs.visits[:,a[ids]].multiply(obs.visits[:,b[ids]])
                        s-=np.asarray(vv.sum(1)).ravel()
                    scores.append(s)
                x=np.mean(scores,0);err=abs(x-truth);decision=ranks(x)<k
                f=np.nan
                if m!='B04':
                    prev=old.loc[draw,level,m]
                    assert np.isclose(prev.mae,err.mean()) and prev.wrong_in==(decision&~ref).sum()
                    f=prev.link_f1
                report(m,decision,np.ones(n,bool),'full',mae=err.mean(),local=err[band].mean(),outside=err[~band].mean(),
                    target_mae=err[ref].mean(),other_mae=err[~ref].mean(),link_f1=f,jaccard=(decision&ref).sum()/(decision|ref).sum(),joint=amounts['JointBudgeted']/n)
                if m=='B06':continue
                sx=np.sort(x);conf=abs(x-(sx[k]+sx[k-1])/2)
                if m=='B07' and len(ids):conf/=1+np.asarray(vv@(1-p[ids])).ravel()
                if m=='B08' and len(ids):
                    rank=ranks(x)
                    conf=(abs(rank-k+.5))/(1+abs(rank-ranks(bounds.estimate)))
                if m=='B09':
                    freq=np.mean([ranks(score)<k for score in scores],axis=0)
                    decision=freq>.5;conf=abs(freq-.5)
                order=ranks(-conf)
                for policy,num in {**amounts,**{str(q):int(n*q/100) for q in [20,40,60,80,100]}}.items():
                    report(m,decision,order<num,policy)
    pd.DataFrame(rows).to_csv(file.with_suffix('.tmp'),index=False)
    file.with_suffix('.tmp').replace(file);print(course,flush=True)
x=pd.concat([pd.read_csv(f) for f in dest.glob('???_?????.csv')])
assert x.course.nunique()==22
x.groupby(['module','level','method','policy','budget']).mean(numeric_only=True).groupby(['level','method','policy','budget']).mean().to_csv(dest/'summary.csv')
