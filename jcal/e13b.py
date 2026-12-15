"""E13-B: frozen policy replay, six checkpoints; conservative pair bounds plus negative-aware MILP."""
import argparse,time
import pandas as pd,numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,eye,hstack,vstack
from .e11 import pair
from .e09 import reference
from .e13a import CACHE,OUT,load_panel,SplitSimulator,Recovery,project,ranks,budgets,classify
from dapa.provenance import rank_bounds
def solve(V,types,u,i,rivals,worst,ok):
    # For worst rank, delete matches that reduce focal count. For best, keep only these.
    # Objective: maximize flips from the empty matching among relevant rivals.
    delta=u[rivals]-u[i]+(rivals>i)
    mask=delta>0 if worst else delta<=0
    rivals,delta=rivals[mask],delta[mask]
    if not len(rivals): return 0,'trivial'
    take=(V[rivals].any(0) if worst else V[i])
    cols=np.flatnonzero(take)
    a,b=np.triu_indices(len(cols),1)
    a,b=cols[a],cols[b]
    keep=ok[a,b]&(types[a]==types[b])&((V[i,a]&V[i,b])!=worst)
    a,b=a[keep],b[keep]
    if len(a)*len(rivals)>2000000 or len(a)>5000: return None,'size_limit'
    X=V[rivals]
    gain=X[:,a]&X[:,b]
    if not worst: gain=~gain
    use=gain.any(0)
    a,b,gain=a[use],b[use],gain[:,use]
    m,q=len(a),len(rivals)
    if not m:return 0,'trivial'
    inc=csr_matrix((np.ones(2*m),(np.r_[a,b],np.tile(np.arange(m),2))),shape=(V.shape[1],m))
    need=delta if worst else 1-delta
    A=vstack([hstack([inc,csr_matrix((V.shape[1],q))]),hstack([-csr_matrix(gain,dtype=float),eye(q).multiply(need)])])
    res=milp(np.r_[np.zeros(m),-np.ones(q)],integrality=1,bounds=Bounds(0,1),
        constraints=LinearConstraint(A,-np.inf,np.r_[np.ones(V.shape[1]),np.zeros(q)]),
        options={'time_limit':0.5,'mip_rel_gap':0})
    if res.status==1:return None,'timeout'
    if not res.success: raise RuntimeError(res.message)
    return int(round(-res.fun)),'optimal'



def validate():
    rng=np.random.default_rng(13002)
    for _ in range(20):
        v=rng.random((10,8))<.5
        t=rng.integers(0,2,8)
        ok=np.triu(rng.random((8,8))<.65,1)&(t[:,None]==t)
        _,_,l,h,_=reference(v,[],list(zip(*np.where(ok))))
        u=v.sum(1);r=ranks(u)+1
        for i in range(len(u)):
            for w in [False,True]:
                val,status=solve(v,t,u,i,np.flatnonzero(np.arange(len(u))!=i),w,ok)
                if val is None or r[i]+(val if w else -val)!=(h if w else l)[i]:raise ValueError('solver check failed')

def evaluate(obs,pos,no,k,stored):
    rec=Recovery(obs)
    n=len(rec.raw)
    b=rec.bounds(pos,len(obs.types)//2)
    u=b.estimate
    free=b.unknown_columns
    count=b.unknown_by_type
    edges=count*(count-1)//2
    ok=np.ones((len(free),len(free)),bool)
    V=obs.visits.toarray().astype(bool)
    for a,c in no:
        ok[a,c]=ok[c,a]=False
        if free[a] and free[c]:
            edges[:,b.type_code[a]]-=V[:,a]&V[:,c]
    low=u-np.minimum(count//2,edges).sum(1)
    mar=classify(low,u,k)
    if not np.array_equal(mar,stored):raise ValueError('A replay mismatch')
    start=time.perf_counter()
    first,last=rank_bounds(low,u)
    ids=np.flatnonzero(mar==0)
    # Complete type graph is a relaxation. Intersect with valid bounds after exclusions.
    def refine(indices):
        for ix,s,p in pair(obs,b,indices):
            earlier=np.arange(n)<ix[:,None]
            s|=(u<low[ix,None])|((u==low[ix,None])&earlier)
            p&=(low<u[ix,None])|((low==u[ix,None])&(earlier|(np.arange(n)==ix[:,None])))
            yield ix,s,p
    for ix,s,p in refine(ids):
        first[ix]=s.sum(1);last[ix]=p.sum(1)
    def decision():return np.where(last<=k,1,np.where(first>k,-1,0))
    tight=decision()
    pt=time.perf_counter()-start
    start=time.perf_counter()
    rank=ranks(u)+1;status=[]
    for w in [False,True]:
        pool=np.flatnonzero((tight==0)&((rank<=k)==w))
        if not len(pool):continue
        i=pool[np.argmin(last[pool]-k if w else k+1-first[pool])]
        _,s,p=next(refine(np.array([i])))
        val,flag=solve(V[:,free],b.type_code[free],u,i,np.flatnonzero(p[0]&~s[0]),w,ok[free][:,free])
        status.append(str(i)+':'+flag)
        if val is not None:
            if w:last[i]=rank[i]+val
            else:first[i]=rank[i]-val
    return tight,decision(),pt,time.perf_counter()-start,'|'.join(status) or 'none'

def run(smoke):
    src=OUT.parent/'E13a_30_22'
    out=OUT.parent/('E13b_smoke' if smoke else 'E13b_replay')
    out.mkdir(exist_ok=True)
    data=pd.read_csv(CACHE/'enrollments.csv')
    files=[];seen=set()
    for i,(course,meta) in enumerate(data.groupby('presentation',sort=True)):
        module=course[:3]
        if module in seen or (smoke and seen):continue
        seen.add(module)
        panel,events,_=load_panel(CACHE,meta,'56d','exposed')
        sim=SplitSimulator(panel,events,'balanced',np.random.default_rng([2026121503,i,0]))
        k=int(np.ceil(.2*len(panel)))
        ref=ranks(sim.base.tocsr().getnnz(axis=1))<k
        for d in ([0] if smoke else [0,14,29]):
            obs,key=project(sim,int(np.random.SeedSequence([2026121503,i,d]).generate_state(1)[0]))
            hist=pd.read_parquet(src/f'{course}_{d:02}.parquet')
            truth={tuple(sorted(e)) for e in key}
            for level in [0,.25,.5]:
                file=out/f'{course}_{d}_{int(level*100)}.csv'
                files.append(file)
                if file.exists() and len(pd.read_csv(file))==42:continue
                rows=[]
                for m,label in [('Random','Random'),('Boundary-aware','Boundary'),('DAPA-Active','Active')]:
                    g=hist[(hist.method==m)&(hist.level==level)].set_index('step')
                    pos=list(map(tuple,key[:int(np.floor(level*len(key)+.5))]))
                    used=set(np.ravel(pos));no=set()
                    for step in range(201):
                        if step:
                            a,c,ans=map(int,g.loc[step,['a','b','answer']])
                            if (a,c) in no or a in used or c in used or ans!=int((a,c) in truth):raise ValueError('query mismatch')
                            if ans:pos.append((a,c));used.update([a,c])
                            else:no.add((a,c))
                        if step not in budgets:continue
                        mar=np.frombuffer(g.at[step,'state'],np.int8)
                        tight,joint,pt,jt,status=evaluate(obs,pos,no,k,mar)
                        if np.any((mar!=0)&(tight!=mar)) or np.any((tight!=0)&(joint!=tight)):raise ValueError('lost certificate')
                        for name,z in [('Marginal',mar),('Pairwise',tight),('Joint',joint)]:
                            if np.any((z==1)&~ref) or np.any((z==-1)&ref):raise ValueError('false certification')
                            if name=='Pairwise' and label!='Active':continue
                            rows.append(dict(module=module,course=course,draw=d,level=level,budget=step,method=label+'-'+name,
                                cert_rate=np.mean(z!=0),in_rate=np.mean(z[ref]==1),unresolved=np.mean(z==0),false_cert=0,
                                query_seconds=g.at[step,'seconds'],pair_seconds=pt if name!='Marginal' else 0,
                                solver_seconds=jt if name=='Joint' else 0,status=status if name=='Joint' else 'na',
                                extra_vs_pair=np.count_nonzero(joint)-np.count_nonzero(tight) if name=='Joint' else 0))
                pd.DataFrame(rows).to_csv(file.with_suffix('.tmp'),index=False)
                file.with_suffix('.tmp').replace(file)
                print(f'[{len(files)}/{3 if smoke else 63}]',file.stem,flush=True)
    x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    keys=['module','draw','level','method']
    if x.duplicated(keys+['budget']).any() or len(x)!=(126 if smoke else 2646):raise ValueError('incomplete')
    x.to_csv(out/'metrics.csv',index=False)
    curves=x.pivot(index=keys,columns='budget',values='cert_rate')[budgets]
    curves['auc6']=np.trapezoid(curves.values,budgets,axis=1)/200
    curves.to_csv(out/'curves.csv')
    x.groupby(['level','method','budget']).mean(numeric_only=True).to_csv(out/'summary.csv')
    print('Completed',len(x),'rows',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    validate()
    print('Enumeration passed',flush=True)
    run(args.smoke)

