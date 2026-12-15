"""Small-instance reference and independent shared-map integer optimisation."""
from itertools import combinations
from pathlib import Path
import time
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import Bounds, LinearConstraint, milp
from dapa.data import load_panel
from dapa.provenance import rank_bounds

CACHE = Path("data/processed/oulad")
OUT = Path("outputs/jcal/E09")
SEED = 2026121501

def maps(edges):
    if not edges:
        yield ()
        return
    u, v = edges[0]
    yield from maps(edges[1:])
    for rest in maps([e for e in edges[1:] if u not in e and v not in e]):
        yield ((u,v),) + rest

def reference(visits, positive, unknown):
    counts = []
    for matching in maps(unknown):
        labels = np.arange(visits.shape[1])
        for a,b in positive + list(matching):
            labels[b] = a
        counts.append([len(set(labels[row])) for row in visits])
    values = np.asarray(counts)
    ranks = values.argsort(axis=1,kind="stable").argsort(axis=1)+1
    return values.min(0), values.max(0), ranks.min(0), ranks.max(0), len(counts)

def graph(visits, positive, unknown):
    upper = visits.sum(1)
    for a,b in positive:
        upper -= visits[:,a] & visits[:,b]
    g = nx.Graph()
    g.add_edges_from(unknown)
    lower = upper - [len(nx.max_weight_matching(g.subgraph(np.flatnonzero(row)),maxcardinality=True))
                     for row in visits]
    return lower,upper

def joint(visits, upper, unknown):
    # j outranks i iff Cj - Ci + 1[j>i] <= 0. One matching serves every comparison.
    n,m = visits.shape
    if not unknown:
        return rank_bounds(upper,upper)
    edges = np.asarray(unknown)
    effect = (visits[:,edges[:,0]] & visits[:,edges[:,1]]).astype(int)
    incidence = (np.arange(m)[:,None,None] == edges).any(2)
    ranks = np.zeros((2,n),int)
    for i in range(n):
        delta = upper-upper[i]+(np.arange(n)>i)
        coef = effect[i]-effect
        sure = (delta+np.maximum(coef,0).sum(1)<=0)
        possible = delta+np.minimum(coef,0).sum(1)<=0
        mix = possible & ~sure
        ranks[:,i] = sure.sum()
        q = int(mix.sum())
        if not q:
            continue
        big = 2*m+2
        A = np.block([[incidence,np.zeros((m,q))],[coef[mix],big*np.eye(q)]])
        constraint = LinearConstraint(A,np.r_[np.zeros(m),1-delta[mix]],
                                      np.r_[np.ones(m),big-delta[mix]])
        for ix,sign in enumerate([1,-1]):
            result = milp(np.r_[np.zeros(len(edges)),sign*np.ones(q)],
                          integrality=1,bounds=Bounds(0,1),constraints=constraint,
                          options={"time_limit":10,"mip_rel_gap":0})
            if not result.success:
                raise RuntimeError(result.message)
            ranks[ix,i] += round(sign*result.fun)
    return ranks

def run(repeats=100):
    OUT.mkdir(exist_ok=True,parents=True)
    data=pd.read_csv(CACHE/"enrollments.csv")
    panel,events,_=load_panel(CACHE,data[data.presentation=="AAA_2013J"],"56d","exposed")
    real=pd.crosstab(events.user,events.original).reindex(panel.index,fill_value=0).to_numpy()>0
    rows=[]
    for cfg,(m,n,k,density,rate) in enumerate([(6,10,2,1,0),(8,10,3,.5,.25),
            (10,20,3,.2,.5),(12,20,4,.5,.75),(16,50,4,.2,.75),(8,10,2,.5,.25)]):
        for draw in range(repeats):
            started=time.perf_counter()
            seed=int(np.random.SeedSequence([SEED,cfg,draw]).generate_state(1)[0])
            rng=np.random.default_rng(seed)
            V=(real[np.ix_(rng.choice(len(real),n,False),rng.choice(real.shape[1],m,False))]
               if cfg==5 else rng.random((n,m))<.45)
            types=rng.permutation(np.arange(m)%k)
            edges=[e for e in combinations(range(m),2) if types[e[0]]==types[e[1]] and rng.random()<density]
            rng.shuffle(edges)
            truth=set()
            used=set()
            for e in edges:
                if used.isdisjoint(e) and rng.random()<.5:
                    truth.add(e)
                    used.update(e)
            previous=None
            for fraction in (0,rate,1):
                known=set(edges[:round(len(edges)*fraction)])
                positive=list(known & truth)
                fixed={v for e in positive for v in e}
                unknown=[e for e in edges if e not in known and fixed.isdisjoint(e)]
                lo,hi,rmin,rmax,total=reference(V,positive,unknown)
                low,high=graph(V,positive,unknown)
                first,last=joint(V,high,unknown)
                a,b=rank_bounds(low,high)
                if not (np.array_equal([lo,hi,rmin,rmax],[low,high,first,last])
                        and (a<=first).all() and (b>=last).all()):
                    raise AssertionError((cfg,draw,fraction))
                if previous is not None:
                    prevlo,prevhi,prevmin,prevmax=previous
                    assert (low>=prevlo).all() and (high<=prevhi).all()
                    assert (first>=prevmin).all() and (last<=prevmax).all()
                previous=low,high,first,last
                for f in [.1,.2,.3]:
                    cut=int(np.ceil(n*f))
                    rows.append(dict(config=cfg,source="OULAD_matrix" if cfg==5 else "synthetic",
                        resources=m,learners=n,types=k,density=density,draw=draw,seed=seed,
                        disclosure=fraction,group=f,maps=total,marginal=int(((b<=cut)|(a>cut)).sum()),
                        joint=int(((last<=cut)|(first>cut)).sum()),false_cert=0,agreement=1,
                        elapsed=time.perf_counter()-started))
        print("Passed configuration",cfg,flush=True)
    pd.DataFrame(rows).drop_duplicates(["config","draw","disclosure","group"]).to_csv(
        OUT/f"verified_{repeats}.csv",index=False)

if __name__=="__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 100)
