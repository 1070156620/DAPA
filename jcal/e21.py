from .e13a import *
from .e11 import evaluate
from itertools import product
root=OUT.parent;dest=root/'E21';dest.mkdir(exist_ok=True)
rows=[]
for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
    params=json.loads((root/'E12b_30'/f'{course[:3]}.json').read_text())
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([21001,i]))
    ref=ranks(sim.base.tocsr().getnnz(axis=1))<int(np.ceil(.2*len(panel)))
    for d in range(2):
        seed=int(np.random.SeedSequence([21002,i,d]).generate_state(1)[0])
        obs,key=project(sim,seed)
        a,b,j,cell=features(obs)
        V=obs.visits.T.toarray().astype(bool);deg=V.sum(1)
        base=a,b,np.array(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],Recovery(obs).type_code
        bounds=Recovery(obs).bounds(key[:int(len(key)*.5+.5)],len(V)//2)
        z,status=evaluate(obs,bounds,ref)
        for method in ['Marginal','Pairwise','JointBudgeted']:
            v=z[method].to_numpy();assert not (((v==1)&~ref)|((v==-1)&ref)).any()
            rows.append(dict(course=course,module=course[:3],seed=seed,method=method,target=np.mean(v[ref]==1),cert=np.mean(v!=0)))
        for method in ['DAPA-Active','Boundary-aware','Link-uncertainty','Co-visit']:
            g=pd.DataFrame(trial(obs,key,ref,.5,params,seed,method,base))
            rows.append(dict(course=course,module=course[:3],seed=seed,method=method,target=g.inside.iloc[-1]/ref.sum(),cert=g.cert.iloc[-1]/len(ref),auc=np.trapezoid(g.cert/len(ref))/200))
    print(course,flush=True)
x=pd.DataFrame(rows);x.to_csv(dest/'replication.csv',index=False)
diff=[]
signs=np.array(list(product([-1,1],repeat=7)))
for metric,a,b in [('target','JointBudgeted','Marginal'),('auc','DAPA-Active','Boundary-aware'),('auc','DAPA-Active','Link-uncertainty'),('auc','DAPA-Active','Co-visit')]:
    y=x.groupby(['module','method'])[metric].mean().unstack()
    v=(y[a]-y[b]).to_numpy();delta=v.mean()
    lo,hi=np.quantile(np.random.default_rng(21003).choice(v,(10000,7)).mean(1),[.025,.975])
    diff.append(dict(metric=metric,first=a,second=b,delta=delta,lower=lo,upper=hi,p=np.mean(abs((signs*v).mean(1))>=abs(delta)-1e-12)))
p=pd.DataFrame(diff).sort_values('p');p['holm']=np.minimum(1,np.maximum.accumulate(p.p.to_numpy()*np.arange(4,0,-1)))
p.to_csv(dest/'paired.csv',index=False)
