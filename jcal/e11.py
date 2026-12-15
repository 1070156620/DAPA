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
        options={'time_limit':0.5,'mip_rel_gap':0})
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
    for ix,s,p in pair(obs,b,ids):
        first[ix],last[ix]=s.sum(1),p.sum(1)
    def state():return np.where(last<=k,1,np.where(first>k,-1,0))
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

def audit(draws, split=25):
    proof=pd.read_csv(OUT/"verified_100.csv")
    if len(proof)!=5100 or proof.false_cert.sum() or proof.agreement.min()!=1:
        raise ValueError("E09 validation incomplete")
    out=OUT.parent/f"E11_{draws}"
    files=[]
    out.mkdir(parents=True,exist_ok=True)
    enrol=pd.read_csv(CACHE/"enrollments.csv")
    rows=[]
    total=0
    for idx,(course,meta) in enumerate(enrol.groupby("presentation",sort=True)):
        panel,events,_=load_panel(CACHE,meta,"56d","exposed")
        total+=len(panel)
        results=panel.final_result.to_numpy()
        for mech_id,mech in enumerate(["balanced","stochastic","day_routing"]):
            base=out/f"{course}_{mech}"
            files.append(base.with_suffix('.csv'))
            if files[-1].exists() and base.with_suffix('.parquet').exists():
                print('Resuming: skipped',base,flush=True)
                continue
            rows,parts=[],[]
            allocator=np.random.default_rng([2026121503,idx,mech_id])
            sim=SplitSimulator(panel,events,mech,allocator)
            original=sim.base.tocsr().getnnz(axis=1)
            for draw in range(draws):
                seed=int(np.random.SeedSequence([2026121503,idx,draw]).generate_state(1)[0])
                rng=np.random.default_rng(seed)
                selected=rng.choice(sim.eligible,int(np.ceil(len(sim.eligible)*(split/100))),replace=False)
                obs,key=sim.project(selected,rng)
                rec=Recovery(obs)
                prior=None
                for level in [0,.25,.5,.75,1]:
                    start=time.perf_counter()
                    known=key[:int(np.floor(level*len(key)+.5))]
                    # At full disclosure the catalogue also confirms all remaining singletons.

                    b=rec.bounds(known,obs.visits.shape[1]//2,fully_mapped=level==1)
                    ref=group_set(original,panel.index,.2)[0]
                    frame,status=evaluate(obs,b,ref)
                    elapsed=time.perf_counter()-start
                    frame['level']=level
                    frame['draw']=draw
                    frame['row']=np.arange(len(panel))
                    parts.append(frame)
                    for method in ['Marginal','Original','Pairwise','JointBudgeted']:
                        state=frame[method].to_numpy()
                        wrong=((state==1)&~ref)|((state==-1)&ref)
                        if wrong.any():raise ValueError((course,draw,method,'false certificate'))
                        width=None
                        if method in ('Pairwise','JointBudgeted'):
                            prefix='pair' if method=='Pairwise' else 'joint'
                            width=frame[prefix+'_high']-frame[prefix+'_low']
                        rows.append(dict(course=course,module=course[:3],mechanism=mech,draw=draw,seed=seed,
                            disclosure=level,method=method,cert_rate=(state!=0).mean(),in_rate=(state[ref]==1).mean(),
                            out_rate=(state[~ref]==-1).mean(),unresolved=(state==0).mean(),false_cert=int(wrong.sum()),
                            extra_in=int(((state==1)&(frame.Original!=1)).sum()),status=status,scenario_seconds=elapsed,
                            mean_width=width.mean() if width is not None else np.nan,
                            p95_width=np.quantile(width,.95) if width is not None else np.nan))
                if (draw+1)%5==0:print(course,mech,draw+1,flush=True)
            pd.concat(parts,ignore_index=True).to_parquet(base.with_suffix('.parquet'),index=False)
            pd.DataFrame(rows).to_csv(base.with_suffix('.tmp'),index=False)
            base.with_suffix('.tmp').replace(base.with_suffix('.csv'))
            print(f'[{idx*3+mech_id+1}/66]',course,mech,flush=True)
    allrows=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    if len(allrows)!=66*draws*5*4 or allrows.duplicated(['course','mechanism','draw','disclosure','method']).any() or allrows.false_cert.sum():
        raise ValueError('incomplete or invalid outputs')
    allrows.to_csv(out/'metrics.csv',index=False)
    keys=['mechanism','disclosure','method']
    ms=allrows.groupby(['module']+keys)[['cert_rate','in_rate','out_rate','unresolved','extra_in','mean_width','p95_width']].mean()
    ms.to_csv(out/'module.csv')
    ms.groupby(keys).mean().to_csv(out/'summary.csv')
    print('Completed',len(allrows)//4,'scenarios',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--draws',type=int,choices=[1,30],default=30)
    args=p.parse_args()
    check()
    print('Enumeration passed',flush=True)
    audit(args.draws)

