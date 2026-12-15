"""Paired OULAD coverage and educational review experiments, without hidden pair caps."""
import argparse
import time
import numpy as np
import pandas as pd
from dapa.provenance import SplitSimulator, Recovery, certify
from dapa.statistics import group_set
from dapa.data import load_panel
from .e09 import CACHE, OUT

def audit(draws, split=25):
    proof=pd.read_csv(OUT/"verified_100.csv")
    if len(proof)!=5100 or proof.false_cert.sum() or proof.agreement.min()!=1:
        raise ValueError("E09 validation incomplete")
    out=OUT.parent/f"oulad_{draws}"
    if split != 25:
        out=OUT.parent/"split_sensitivity"/f"split_{split}_draws_{draws}"
    out.mkdir(parents=True,exist_ok=True)
    enrol=pd.read_csv(CACHE/"enrollments.csv")
    rows=[]
    total=0
    for idx,(course,meta) in enumerate(enrol.groupby("presentation",sort=True)):
        panel,events,_=load_panel(CACHE,meta,"56d","exposed")
        total+=len(panel)
        results=panel.final_result.to_numpy()
        for mech_id,mech in enumerate(["balanced","stochastic","day_routing"]):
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
                    bounds=rec.bounds(known,obs.visits.shape[1]//2,fully_mapped=level==1)
                    lo,hi=bounds.binary_low,bounds.estimate
                    assert (lo<=original).all() and (original<=hi).all()
                    if prior is not None:
                        assert (lo>=prior[0]).all() and (hi<=prior[1]).all()
                    prior=(lo,hi)
                    width=hi-lo
                    checks,_,_=certify(obs,bounds,[.1,.2,.3],36)
                    for frac,marginal,old in checks:
                        ref=group_set(original,panel.index,frac)[0]
                        for method,score,state in [('Visible',rec.raw,None),('Verified',hi,None),
                                                   ('Marginal',None,marginal),('Original',None,old)]:
                            if state is None:
                                state=np.where(group_set(score,panel.index,frac)[0],1,-1)
                            inside=state==1
                            outside=state==-1
                            wrong_in=int((inside & ~ref).sum())
                            wrong_out=int((outside & ref).sum())
                            if score is None and (wrong_in or wrong_out):
                                raise ValueError((course,draw,mech,level,method))
                            rows.append(dict(module=course[:3],presentation=course,draw=draw,seed=seed,
                                mechanism=mech,disclosure=level,fraction=frac,method=method,
                                registrations=len(panel),width=width.mean(),p95_width=np.quantile(width,.95),
                                point_rate=(width==0).mean(),untyped_width=(hi-bounds.wide_low).mean(),
                                mae=np.mean(abs(score-original)) if score is not None else np.nan,
                                wrong_in=wrong_in,wrong_out=wrong_out,unresolved=int((state==0).sum()),
                                in_rate=(inside & ref).sum()/ref.sum(),out_rate=(outside & ~ref).sum()/(~ref).sum(),
                                cert_rate=(state!=0).mean(),withdrawn_in=int((inside & (results=="Withdrawn")).sum()),
                                included=int(inside.sum()),elapsed=time.perf_counter()-start))
        print(course,len(rows),flush=True)
    assert total==29803 and len(rows)==22*3*draws*5*3*4
    frame=pd.DataFrame(rows)
    if split != 25:
        frame["split_percent"]=split
    frame.to_parquet(out/"paired.parquet",index=False)
    frame.to_csv(out/"paired.csv",index=False)
    keys=["mechanism","disclosure","fraction","method"]
    metrics=["width","p95_width","point_rate","untyped_width","mae","wrong_in","wrong_out",
             "unresolved","in_rate","out_rate","cert_rate","withdrawn_in","included"]
    module=frame.groupby(["module"]+keys)[metrics].mean().reset_index()
    module.to_csv(out/"module.csv",index=False)
    module.groupby(keys)[metrics].mean().to_csv(out/"summary.csv")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--draws",type=int,default=30,choices=[1,30])
    parser.add_argument("--split",type=int,default=25,choices=[10,25,50])
    args=parser.parse_args()
    audit(args.draws,args.split)
