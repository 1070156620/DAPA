"""Exact small-scale OULAD pilot. Only the evaluator sees the hidden matching."""
import numpy as np
import pandas as pd
from itertools import combinations
from dapa.data import load_panel
from dapa.provenance import SplitSimulator,rank_bounds
from .e09 import CACHE,OUT,reference

def states(V,pos,edges):
    lo,hi,first,last,count=reference(V,pos,edges)
    a,b=rank_bounds(lo,hi)
    k=int(np.ceil(.2*len(V)))
    def classify(left,right):
        return np.where(right<=k,1,np.where(left>k,-1,0))
    return classify(first,last),classify(a,b),count

def update(pos,edges,e,yes):
    if yes:
        return pos+[e],[p for p in edges if set(p).isdisjoint(e)]
    return pos,[p for p in edges if p!=e]

def choose(V,pos,edges,method,rng):
    if method=="random":
        return edges[rng.integers(len(edges))]
    def utility(e):
        if method=="co_visit":
            return (V[:,e[0]] & V[:,e[1]]).sum()
        sizes=[]
        for yes in [True,False]:
            decision,_,_=states(V,*update(pos,edges,e,yes))
            sizes.append(np.count_nonzero(decision))
        return min(sizes),sum(sizes)
    return max(edges,key=utility)

def run():
    if not (OUT/"verified_100.csv").exists():
        raise RuntimeError("Complete E09 first")
    rows=[]
    data=pd.read_csv(CACHE/"enrollments.csv")
    for idx,(name,meta) in enumerate(data.groupby("presentation")):
        panel,events,_=load_panel(CACHE,meta,"56d","exposed")
        sim=SplitSimulator(panel,events,"balanced",np.random.default_rng(idx))
        for draw in range(3):
            seed=2026121505+100*idx+draw
            rng=np.random.default_rng(seed)
            # Four resources per type if available. Restrict to 6 parents and 20 learners.
            groups=[np.where(sim.types==t)[0] for t in sorted(set(sim.types))]
            groups=[g for g in groups if len(g)>=3]
            if len(groups)<2:
                raise ValueError(name)
            selected=np.concatenate([rng.choice(g,3,False) for g in sorted(groups,key=len,reverse=True)[:2]])
            users=np.sort(rng.choice(len(panel),20,False))
            base=sim.base.tocsr()[users][:,selected].toarray()
            cols=rng.choice(6,2,False)
            left=sim.left.tocsr()[users][:,selected[cols]].toarray()
            right=sim.right.tocsr()[users][:,selected[cols]].toarray()
            visible=base.copy()
            visible[:,cols]=left
            order=rng.permutation(8)
            inverse=np.argsort(order)
            V=np.column_stack([visible,right])[:,order].astype(bool)
            types=np.r_[sim.types[selected],sim.types[selected[cols]]][order]
            truth={tuple(sorted((inverse[c],inverse[j+6]))) for j,c in enumerate(cols)}
            ref=base.sum(1).argsort(kind="stable").argsort()<4
            for method in ["random","co_visit","maximin"]:
                edges=[e for e in combinations(range(8),2) if types[e[0]]==types[e[1]]]
                pos=[]
                for step in range(6):
                    state,marg,num=states(V,pos,edges)
                    assert not ((state==1)&~ref | (state==-1)&ref).any()
                    assert not ((marg!=0)&(marg!=state)).any()
                    row=dict(presentation=name,module=name[:3],seed=seed,draw=draw,method=method,
                             budget=step,maps=num,joint=(state!=0).sum(),marginal=(marg!=0).sum(),
                             certified_in=(state==1).sum(),false_cert=0)
                    rows.append(row)
                    if step<5 and edges:
                        edge=choose(V,pos,edges,method,rng)
                        row.update(query=str(tuple(map(int,edge))),answer=int(edge in truth))
                        pos,edges=update(pos,edges,edge,edge in truth)
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(OUT.parent/"active_pilot.csv",index=False)

if __name__=="__main__":
    run()
