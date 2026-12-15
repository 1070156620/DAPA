from .e13a import *
from dapa.provenance import Observation
dest=OUT.parent/'E19';dest.mkdir(exist_ok=True)
rows=[]
for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([2026121503,i,0]))
    truth=sim.base.tocsr().getnnz(1);k=int(np.ceil(.2*len(panel)));ref=ranks(truth)<k
    for d in range(30):
        obs,key=project(sim,int(np.random.SeedSequence([2026121503,i,d]).generate_state(1)[0]))
        t=Recovery(obs).type_code
        m=int(len(key)*.5+.5);pos=key[:m];unknown=key[m:]
        rng=np.random.default_rng([1919,i,d])
        free=np.setdiff1d(np.arange(len(t)),key.ravel())
        idx=rng.permutation(len(t))
        for kind,levels in dict(clean=[0],missing=[10,25,50],mistyped=[5,10,20],wrong_pair=[1,5,10],omitted=[5,10,20],density=[1,2,4],abstain=[10,25],mixed=[10]).items():
            for level in levels:
                labels=t.copy();known=pos.copy();n=int(len(t)*level/100+.5)
                if kind=='missing':labels[idx[:n]]=-1 # wildcard fallback below
                if kind in ('mistyped','mixed'):labels[idx[:n]]=(labels[idx[:n]]+1)%(t.max()+1)
                if kind=='abstain':known=pos[:int(m*(1-level/100)+.5)]
                if kind=='wrong_pair':
                    for j in np.random.default_rng([1905,i,d]).permutation(m)[:int(m*level/100+np.random.default_rng([1906,i,d]).random())]:
                        v=free[(t[free]==t[pos[j,0]])&~np.isin(free,known)]
                        if len(v):known[j,1]=v[0]
                if kind=='density':
                    block=np.random.default_rng([1920,i,d]).integers(0,4,len(t))
                    block[key[:,1]]=block[key[:,0]]
                    labels=t*4+block%level
                if kind in ('omitted','mixed'):
                    z=unknown[:int(len(unknown)*level/100+.5),1]
                    labels[z]=t.max()+1+np.arange(len(z))
                if kind=="missing" and n:labels[:]=0 # global conservative fallback per Recovery
                labels[known[:,1]]=labels[known[:,0]]
                b=Recovery(Observation(obs.visits,labels.astype(str))).bounds(known,len(t)//2)
                lo,hi=b.binary_low,b.estimate
                s=classify(lo,hi,k)
                wrong=int(((s==1)&~ref).sum()+((s==-1)&ref).sum())
                errors=int((known[:,1]!=pos[:len(known),1]).sum())
                feasible=not errors and np.all(labels[key[:,0]]==labels[key[:,1]])
                covered=(lo<=truth)&(hi>=truth)
                if feasible:assert covered.all() and wrong==0
                rows.append(dict(course=course,module=course[:3],draw=d,kind=kind,level=level,wrong_links=errors,feasible=feasible,
                   coverage=covered.mean(),width=(hi-lo).mean(),cert=np.mean(s!=0),target=np.mean(s[ref]==1),wrong=wrong,risk=wrong/max(1,np.count_nonzero(s))))
    print(course)
x=pd.DataFrame(rows);x.to_csv(dest/'paired.csv',index=False)
x.groupby(['module','kind','level']).mean(numeric_only=True).groupby(['kind','level']).mean().to_csv(dest/'summary.csv')

