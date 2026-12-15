"""E11: cutoff-oriented pair bounds plus budgeted shared-map MILP refinement."""
import numpy as np, pandas as pd, time, argparse
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix,eye,hstack,vstack
from dapa.provenance import SplitSimulator, Recovery, Observation, certify,rank_bounds
from dapa.statistics import group_set
from dapa.data import load_panel
from .e09 import CACHE, OUT, reference

def pair(obs,b,ids):
    # Loss of possible pair reductions when more than half a type is shared.
    u=b.estimate.astype(int)
    n=len(u)
    V=obs.visits
    t=b.unknown_by_type
    for start in range(0,len(ids),128):
        ix=ids[start:start+128]
        d=u[None,:]-u[ix,None]+(np.arange(n)[None,:]>ix[:,None])
        low=d-(u-b.binary_low)[None,:]
        high=d+(u-b.binary_low)[ix,None]
        for a in np.unique(b.type_code[b.unknown_columns]):
            x=V[:,b.unknown_columns & (b.type_code==a)]
            z=(x[ix]@x.T).tocoo()
            r,c=z.row,z.col
            lim=(t[:,a]+1)//2
            low[r,c]+=np.maximum(0,z.data-lim[c])
            high[r,c]-=np.maximum(0,z.data-lim[ix[r]])
        yield ix,high<=0,low<=0

def solve(V,types,u,i,rivals,worst):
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
    keep=(types[a]==types[b])&((V[i,a]&V[i,b])!=worst)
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
        options={'time_limit':0.5*factor,'mip_rel_gap':0})
    if res.status==1:return None,'timeout'
    if not res.success: raise RuntimeError(res.message)
    return int(round(-res.fun)),'optimal'

def check():
    rng=np.random.default_rng(101)
    for _ in range(24):
        V=rng.random((9,8))<0.55
        types=rng.integers(0,3,8)
        obs=Observation(csr_matrix(V.astype(int)),types.astype(str))
        b=Recovery(obs).bounds([],4)
        edges=[(i,j) for i in range(8) for j in range(i+1,8) if types[i]==types[j]]
        _,_,lo,hi,_=reference(V,[],edges)
        u=b.estimate
        rank=rank_bounds(u,u)[0]
        for ix,s,p in pair(obs,b,np.arange(9)):
            for i in ix:
                rivals=np.flatnonzero(p[i]&~s[i])
                for worst in (False,True):
                    val,status=solve(V,types,u,i,rivals,worst)
                    if val is None or rank[i]+(val if worst else -val)!=(hi if worst else lo)[i]:
                        raise ValueError('enumeration mismatch')

def evaluate(obs,b,ref):
    n=len(ref)
    k=int(ref.sum())
    first,last=rank_bounds(b.binary_low,b.estimate)
    ids=np.flatnonzero((first<=k)&(last>k))
    basic,_,_=certify(obs,b,[.1,.2,.3],36)
    _,mar,old=basic[1]
    t0=time.perf_counter()
    for ix,s,p in pair(obs,b,ids):
        first[ix],last[ix]=s.sum(1),p.sum(1)
    def state():return np.where(last<=k,1,np.where(first>k,-1,0))
    timing.append(time.perf_counter()-t0)
    tight=state()
    if ((old!=0)&(tight!=old)).any():raise ValueError('pair regression')
    data=dict(reference=ref,Marginal=mar,Original=old,Pairwise=tight,pair_low=first.copy(),pair_high=last.copy())
    statuses=[]
    remaining=np.flatnonzero(tight==0)
    if len(remaining):
        V=obs.visits[:,b.unknown_columns].toarray().astype(bool)
        u=b.estimate
        rank=rank_bounds(u,u)[0]
        for worst in (False,True):
            pool=remaining[(rank[remaining]<=k)==worst]
            if not len(pool):continue
            gap=last[pool]-k if worst else k+1-first[pool]
            i=pool[np.argmin(gap)]
            _,s,p=next(pair(obs,b,np.array([i])))
            rivals=np.flatnonzero(p[0]&~s[0])
            val,status=solve(V,b.type_code[b.unknown_columns],u,i,rivals,worst)
            statuses.append(f'{i}:{int(worst)}:{status}')
            if val is not None:
                if worst:last[i]=rank[i]+val
                else:first[i]=rank[i]-val
    data.update(JointBudgeted=state(),joint_low=first,joint_high=last)
    return pd.DataFrame(data),'|'.join(statuses) or 'none'

import psutil
from .e12b import project,features
from .e13a import trial
import json
dest=OUT.parent/'E20';dest.mkdir(exist_ok=True)
data=pd.read_csv(CACHE/'enrollments.csv')
st=pd.read_csv('outputs/dapa_advanced_main/E1_course_structure.csv').query("window=='56d' and cohort=='exposed'").groupby('presentation').first().sort_values('resources_accessed_in_window')
rows=[]
for ix in (5,10,16):
    course=st.index[ix];meta=data[data.presentation==course]
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng(2001))
    original,key=project(sim,2002)
    params=json.loads((OUT.parent/'E12b_30'/f'{course[:3]}.json').read_text())
    for ixn,n in enumerate([100,500,1000,5000,len(panel)]):
        ids=np.arange(n) if ixn==4 else np.random.default_rng(2003).choice(len(panel),n,replace=n>len(panel))
        ref=rank_bounds(sim.base.tocsr().getnnz(1)[ids],sim.base.tocsr().getnnz(1)[ids])[0]<=int(np.ceil(.2*n))
        t=Recovery(original).type_code
        blocks=np.random.default_rng(2004).integers(0,4,len(t));blocks[key[:,1]]=blocks[key[:,0]]
        for groups in [1,2,4]:
            obs=Observation(original.visits[ids],(4*t+blocks%groups).astype(str))
            a,b,j,cell=features(obs);V=obs.visits.T.toarray().astype(bool);deg=V.sum(1)
            base=a,b,np.array(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],Recovery(obs).type_code
            start=time.perf_counter()
            for r in trial(obs,key,ref,.5,params,2005,'DAPA-Active',base):
                if r['step']==10:break
            active=time.perf_counter()-start
            start=time.perf_counter()
            bounds=Recovery(obs).bounds(key[:int(len(key)*.5+.5)],len(t)//2)
            rank_bounds(bounds.binary_low,bounds.estimate)
            marginal=time.perf_counter()-start
            for factor in ([1,2,5,10] if ixn==4 and groups==1 else [1]):
                timing=[];start=time.perf_counter()
                x,status=evaluate(obs,bounds,ref)
                elapsed=time.perf_counter()-start
                z=x.JointBudgeted.to_numpy()
                assert not (((z==1)&~ref)|((z==-1)&ref)).any()
                rows.append(dict(course=course,n=n,real=ixn==4,m=len(t),groups=groups,density=len(a)*2/len(t)/(len(t)-1),factor=factor,
                    marginal_s=marginal,pair_s=timing[0],pipeline_s=elapsed+marginal,active10_s=active,process_peak_MB=psutil.Process().memory_info().peak_wset/1e6,
                    status=status,extra_joint=np.count_nonzero(z)-np.count_nonzero(x.Pairwise),extra_pair=np.count_nonzero(x.Pairwise)-np.count_nonzero(x.Marginal),active_cert=r['cert']))
                pd.DataFrame(rows).to_csv(dest/'timing.csv',index=False)
            print(course,n,groups,flush=True)
