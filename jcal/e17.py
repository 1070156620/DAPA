from .e13a import *
dest=OUT.parent/'E17'
dest.mkdir(exist_ok=True)
rows=[]
for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation',sort=True)):
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([2026121503,i,0]))
    ref=ranks(sim.base.tocsr().getnnz(axis=1))<int(np.ceil(.2*len(panel)))
    for d in range(30):
        seed=int(np.random.SeedSequence([2026121503,i,d]).generate_state(1)[0])
        obs,key=project(sim,seed)
        rec=Recovery(obs);a,b=key.T
        V=obs.visits
        pop=V.getnnz(0)[a]+V.getnnz(0)[b]
        both=V[:,a].multiply(V[:,b])
        dist=abs(rec.raw-np.partition(rec.raw,ref.sum()-1)[ref.sum()-1])
        def order(s):return np.argsort(-s.astype(float),kind='stable')
        orders=dict(Uniform=np.arange(len(key)),Popularity=order(pop),Rare=order(-pop),
          Type=order(-rec.type_code[a]),Covisit=order(both.getnnz(0)),Boundary=order(both.T@(1/(1+dist))))
        for name,idx in orders.items():
            for pct in [0,10,25,50,75]:
                n=int(len(key)*pct/100+.5)
                z=rec.bounds(key[idx[:n]],V.shape[1]//2)
                s=classify(z.binary_low,z.estimate,ref.sum())
                assert not (((s==1)&~ref)|((s==-1)&ref)).any()
                if pct==0:initial=np.count_nonzero(s)
                rows.append(dict(course=course,module=course[:3],draw=d,method=name,pct=pct,known=n,width=(z.estimate-z.binary_low).mean(),cert=np.mean(s!=0),target=np.mean(s[ref]==1),gain_per_link=(np.count_nonzero(s)-initial)/n if n else np.nan))
    print(course)
x=pd.DataFrame(rows);assert len(x)==19800
x.to_csv(dest/'paired.csv',index=False)
x.groupby(['module','method','pct']).mean(numeric_only=True).groupby(['method','pct']).mean().to_csv(dest/'summary.csv')
