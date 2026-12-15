"""Independent module and presentation folds for the context-specific policy audit."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .experiment import B_TRANSFORMS, CRITERIA, T_STRICT, seed_number
from .indicators import EPS, EXPECT, SCORES, base_indicators, fit_reference, score
from .provenance import Recovery, SplitSimulator
from .statistics import group_set, pct, score_association, interval
from .transforms import behavior, strict_representation

POLICIES = ("S1_association", "S2_stability", "S3_response", "S4_DAPA",
            "A_drop_mapping", "A_drop_response", "A_drop_criterion")
LIBRARY = [s for s in SCORES if s not in ("constant","canonical_types")]
SPLIT_ID = ["fold_kind","fold","phase","presentation","mechanism","rate","repeat","seed"]


def save(out, name, rows):
    if len(rows):
        path=out/f"{name}.csv"
        pd.DataFrame(rows).to_csv(path,index=False,header=not path.exists(),mode="a")


def rng(seed,*args):
    return np.random.default_rng(seed_number(seed,*args))


def scenario_trials(sim, cfg, seed, context):
    """Shared resource draws and nested disclosure order, independent opaque labels."""
    draw_ctx={k:v for k,v in context.items() if k!="mechanism"}
    for rate in cfg["split_rates"]:
        count=int(np.ceil(rate*len(sim.eligible)))
        for rep in range(1,cfg["split_repeats"]+1):
            s=seed_number(seed,draw_ctx,rate,rep)
            gen=np.random.default_rng(s)
            # Choice order is a uniform disclosure order, kept nested across levels.
            wanted=gen.choice(sim.eligible,size=count,replace=False)
            obs,truth=sim.project(wanted,gen)
            yield {**context,"rate":rate,"repeat":rep,"seed":str(s)}, Recovery(obs), truth, sim.resources[wanted]


def revealed(count, fraction):
    return int(np.floor(count*fraction+.5))


def folds(data, kinds):
    for kind in kinds:
        key=(lambda p:p.split("_",1)[0]) if kind=="module" else (lambda p:p)
        for label in sorted({key(p) for p in data}):
            tests=[p for p in data if key(p)==label]
            training=[p for p in data if key(p)!=label]
            ids=set().union(*(set(data[p].panel.index) for p in tests))
            yield kind,label,training,tests,ids


@dataclass
class Course:
    panel: pd.DataFrame
    events: pd.DataFrame
    base: pd.DataFrame
    reps: dict
    probes: dict


def make_course(panel, events, catalog, cfg, p):
    baseline=base_indicators(panel,events)
    reps={}
    for t in T_STRICT:
        changed = strict_representation(events,t,rng(cfg["seed"],p,"E8",t))
        reps[t]=base_indicators(panel,changed)
    # The catalogue is course metadata, not held-out learner activity.
    probes={}
    for stage,key in [("development","selection_seed"),("test","test_seed")]:
        probes[stage]={}
        for b in B_TRANSFORMS:
            changed,ids=behavior(panel,events,b,rng(cfg[key],p,"behavior",b),catalog=catalog)
            probes[stage][b]=(base_indicators(panel,changed),pd.Index(ids))
    return Course(panel,events,baseline,reps,probes)


def policy_scores(raw, local, shared):
    full=score(raw,local,shared)[LIBRARY]
    return full.rename(columns={"canonical_resources":"mapped_resources"})


def responsive(course, index, before, local, shared, phase):
    outcomes=[]
    for k,b in enumerate(B_TRANSFORMS):
        data, ids=course.probes[phase][b]
        sample_ids=index.intersection(ids)
        if not len(sample_ids):
            continue
        vals=policy_scores(data.loc[sample_ids],local,shared)
        for s in before:
            original="canonical_resources" if s=="mapped_resources" else s
            direction=EXPECT[SCORES[original][1]][k]
            if direction is None:
                continue
            delta=(vals[s]-before.loc[sample_ids,s]).to_numpy()
            passing=np.abs(delta)<=EPS if direction==0 else delta*direction>EPS
            outcomes.append({"score":s,"behavior":b,"expected":direction,"trials":len(delta),
                             "fail":int((~passing).sum()),"rate":passing.mean()})
    return outcomes


def oracle_free_scores(raw, recovery, truth, cfg, local, shared):
    n=revealed(len(truth),cfg["deployed_mapping"])
    # The analyst receives exactly this subset. The cap is irrelevant to the point estimate.
    point=recovery.bounds(truth[:n], len(truth)-n, fully_mapped=n==len(truth))
    scratch=raw.copy()
    scratch["unique_resources"]=recovery.raw
    scratch["canonical_resources"]=point.estimate
    scratch[["activity_types","canonical_types"]]=np.column_stack((recovery.type_breadth,)*2)
    return policy_scores(scratch,local,shared)


def rank_metrics(original, change, original_ranks, original_groups, ids, fraction):
    if np.array_equal(original,change):
        return 0.,0.,1.
    drift=np.abs(pct(change)-original_ranks)
    altered,_=group_set(change,ids,fraction)
    j=(original_groups & altered).sum() / (original_groups | altered).sum()
    return drift.mean(),np.quantile(drift,.95),j


def selection_evidence(data, keys, excluded, context, cfg, shared):
    # Every score on a course uses the same roster, sample and effect of perturbation.
    course_rows, response_rows=[],[]
    names=list(policy_scores(data[keys[0]].base,fit_reference(data[keys[0]].base),shared))
    for p in keys:
        course=data[p]
        index=course.panel.index[~course.panel.index.isin(excluded)]
        if not len(index):
            continue
        panel=course.panel.loc[index]
        raw=course.base.loc[index]
        local=fit_reference(raw)
        pre=policy_scores(raw,local,shared)
        reference=pre.to_numpy()
        rankings=[pct(pre[s]) for s in names]
        groups=[group_set(pre[s].to_numpy(),index,.20)[0] for s in names]
        max_error=np.zeros(len(names))
        for altered in course.reps.values():
            after=policy_scores(altered.loc[index],local,shared)
            max_error=np.maximum(max_error,np.max(np.abs(after.to_numpy()-reference),axis=0))
        response_rows.extend(responsive(course,index,pre,local,shared,"development"))
        sim=SplitSimulator(panel,course.events.loc[course.events.user.isin(index)],
                           "stochastic",rng(cfg["selection_seed"],context,p,"allocation"))
        means=np.zeros((len(names),2))
        count=0
        common_ctx={**context,"phase":"development","presentation":p,"mechanism":"stochastic"}
        for _,recovery,truth,_ in scenario_trials(sim,cfg,cfg["selection_seed"],common_ctx):
            shifted=oracle_free_scores(raw,recovery,truth,cfg,local,shared).to_numpy()
            for i in range(len(names)):
                mean_rank,_,j=rank_metrics(reference[:,i],shifted[:,i],rankings[i],groups[i],index,.20)
                means[i]+=(mean_rank,j)
            count+=1
        for i,s in enumerate(names):
            course_rows.append({"presentation":p,"score":s,"n":len(panel),"rank_shift":means[i,0]/count,
                               "jaccard":means[i,1]/count,"rho":score_association(panel,pre[s],"completion"),
                               "strict_max_error":max_error[i]})
    course_table=pd.DataFrame(course_rows)
    if not len(course_table):
        raise ValueError(f"No valid development courses in {context}")
    response=pd.DataFrame(response_rows)
    result=[]
    for s,r in course_table.groupby("score"):
        q=response.loc[response.score.eq(s)] if len(response) else pd.DataFrame()
        expected_probes=EXPECT[SCORES["canonical_resources" if s=="mapped_resources" else s][1]]
        required={b for i,b in enumerate(B_TRANSFORMS) if expected_probes[i] in (-1,1)}
        directional=q.loc[q.expected.ne(0)] if len(q) else q
        satisfied=bool(len(directional) and required <= set(directional.behavior) and q.fail.sum()==0)
        result.append({"score":s,"rank_shift":r.rank_shift.mean(),"jaccard":r.jaccard.mean(),
                       "rho":r.rho.mean(),"valid_criterion_presentations":r.rho.notna().sum(),
                       "development_presentations":len(r),
                       "response":1 - directional.fail.sum()/directional.trials.sum()
                                   if len(directional) else np.nan,
                       "unexpected":q.loc[q.expected.eq(0),"fail"].sum() if len(q) else np.nan,
                       "strict":r.strict_max_error.max() <= EPS, "response_pass":satisfied})
    return result,course_rows


def choose(rows, policy):
    """Eligibility, Pareto frontier, then a frozen ordering of operational objectives."""
    if policy=="S1_association":
        feasible=[r for r in rows if np.isfinite(r["rho"])]
        return min(feasible,key=lambda r:(-r["rho"],r["score"]))["score"] if feasible else None,set()
    if policy=="S2_stability":
        return min(rows,key=lambda r:(r["rank_shift"],-r["jaccard"],r["score"]))["score"],set()
    if policy=="S3_response":
        feasible=[r for r in rows if np.isfinite(r["response"])]
        return min(feasible,key=lambda r:(-r["response"],r["unexpected"],r["score"]))["score"] if feasible else None,set()
    feasible=[r for r in rows if r["strict"]
              and (r["response_pass"] or policy=="A_drop_response")
              and ((np.isfinite(r["rho"]) and r["rho"] > EPS) or policy=="A_drop_criterion")
              and (r["score"]!="mapped_resources" or policy!="A_drop_mapping")]
    if not feasible:
        return None,set()
    def objective(s):
        # Removing criterion also removes it from Pareto filtering and tie-breaking.
        return (s["rank_shift"],1-s["jaccard"]) if policy=="A_drop_criterion" else (
            s["rank_shift"],1-s["jaccard"],-s["rho"])
    data=np.array([objective(s) for s in feasible])
    frontier=[]
    for i,row in enumerate(data):
        if not np.any((data <= row + EPS).all(axis=1) & (data < row - EPS).any(axis=1)):
            frontier.append(feasible[i])
    best=min(frontier,key=lambda r:(*objective(r),r["score"]))
    return best["score"],{r["score"] for r in frontier}


def evaluate(data, p, chosen, context, cfg, shared, out):
    course=data[p]
    panel=course.panel
    raw=course.base
    local=fit_reference(raw)
    before=policy_scores(raw,local,shared)
    responses=responsive(course,panel.index,before,local,shared,"test")
    rcols={"score","behavior","rate","trials","fail"}
    write=[]
    for policy,name in chosen.items():
        for r in responses:
            if r["score"]==name:
                write.append({**context,"presentation":p,"policy":policy,
                              **{k:v for k,v in r.items() if k in rcols},"expected":r["expected"]})
    save(out,"E8_heldout_behavior",write)
    prepared={}
    for s in sorted({v for v in chosen.values() if v}):
        values=before[s].to_numpy()
        prepared[s]=(values,pct(values),[group_set(values,panel.index,f)[0] for f in cfg["low_fractions"]],
                     {c:score_association(panel,values,c) for c in CRITERIA})
    for mechanism in ("stochastic",cfg["holdout_mechanism"]):
        sim=SplitSimulator(panel,course.events,mechanism,rng(cfg["test_seed"],context,p,mechanism,"allocation"))
        ctx={**context,"phase":"test","presentation":p,"mechanism":mechanism}
        rows=[]
        for trial,recovery,truth,_ in scenario_trials(sim,cfg,cfg["test_seed"],ctx):
            after=oracle_free_scores(raw,recovery,truth,cfg,local,shared)
            for policy,s in chosen.items():
                if s is None:
                    continue
                x,rank,sets,rho=prepared[s]
                y=after[s].to_numpy()
                associations={}
                for c in CRITERIA:
                    final=score_association(panel,y,c)
                    associations.update({f"{c}_rho_before":rho[c],f"{c}_rho_after":final,
                                         f"{c}_rho_change":final-rho[c]})
                for frac, membership in zip(cfg["low_fractions"],sets,strict=True):
                    shift,tail,j=rank_metrics(x,y,rank,membership,panel.index,frac)
                    rows.append({**trial,"policy":policy,"score":s,"learners":len(panel),"fraction":frac,
                                 "mean_rank_displacement":shift,"p95_rank_displacement":tail,
                                 "jaccard":j,**associations})
        save(out,"E8_heldout",rows)


def validate(data, cfg, out):
    manifests=[]
    for kind,label,training,testing,excluded in folds(data,cfg["validation_folds"]):
        context={"fold_kind":kind,"fold":label}
        print(f"E8 {kind} fold {label}",flush=True)
        train_ids=set().union(*(set(data[p].panel.index) for p in training))
        kept={p:data[p].base.loc[~data[p].base.index.isin(excluded)] for p in training}
        if not any(len(v) for v in kept.values()):
            raise ValueError(f"No development learners outside held-out IDs in {context}")
        used=set().union(*(set(v.index) for v in kept.values()))
        assert not (used & excluded)
        shared=fit_reference(pd.concat(list(kept.values())))
        records, per_course=selection_evidence(data,training,excluded,context,cfg,shared)
        save(out,"E8_development_candidates",[{**context,**r} for r in records])
        save(out,"E8_development_courses",[{**context,**r} for r in per_course])
        chosen={}
        for policy in POLICIES:
            method,frontier=choose(records,policy)
            chosen[policy]=method
            save(out,"E8_policy_selection",[{**context,"policy":policy,"score":method,
                                          "status":"selected" if method else "no_eligible_score",
                                          "pareto_scores":"|".join(sorted(frontier))}])
        manifests.append({**context,"development_presentations":"|".join(training),
                          "test_presentations":"|".join(testing),
                          "development_unique_ids":len(used),"test_unique_ids":len(excluded),
                          "shared_ids_removed":len(train_ids & excluded),"post_split_overlap":len(used & excluded),
                          "development_seed":cfg["selection_seed"],"test_seed":cfg["test_seed"]})
        for p in testing:
            evaluate(data,p,chosen,context,cfg,shared,out)
    save(out,"E8_fold_manifest",manifests)
    summarize(out,cfg)


def summarize(out,cfg):
    held=pd.read_csv(out/"E8_heldout.csv",dtype={"seed":"string"})
    metrics=["mean_rank_displacement","p95_rank_displacement","jaccard",
             "completion_rho_change","pass_among_nonwithdrawn_rho_change"]
    keys=["fold_kind","fold","mechanism","rate","fraction","policy"]
    folded=held.groupby(keys,as_index=False)[metrics].mean()
    folded.to_csv(out/"E8_heldout_fold_summary.csv",index=False)
    paired=[]
    for combo,part in folded.groupby(["fold_kind","mechanism","rate","fraction"]):
        for metric in metrics:
            wide=part.pivot(index="fold",columns="policy",values=metric)
            if "S4_DAPA" not in wide:
                continue
            for candidate in POLICIES:
                if candidate=="S4_DAPA" or candidate not in wide:
                    continue
                data=(wide.S4_DAPA-wide[candidate]).dropna()
                values=interval(data,rng(cfg["test_seed"],combo,metric,candidate),cfg["bootstrap_repeats"])
                paired.append(dict(zip(["fold_kind","mechanism","rate","fraction"],combo,strict=True)) |
                              {"comparison":f"S4_DAPA_minus_{candidate}","metric":metric,**values})
    save(out,"E8_paired_fold_bootstrap",paired)
    behavior=pd.read_csv(out/"E8_heldout_behavior.csv")
    rows=behavior.groupby(["fold_kind","fold","policy","behavior","expected"],as_index=False)[["trials","fail"]].sum()
    rows["conformity"]=1-rows.fail/rows.trials
    rows.to_csv(out/"E8_heldout_behavior_summary.csv",index=False)
    # Ablations report independently measured behavior violations and stability.
    ablations=folded.loc[folded.policy.str.startswith(("A_", "S4_"))]
    ablations.to_csv(out/"E7_ablation_heldout.csv",index=False)
    expected=behavior.loc[behavior.policy.str.startswith(("A_", "S4_"))]
    by_fold=expected.groupby(["fold_kind","fold","policy"],as_index=False)[["trials","fail"]].sum()
    picked=pd.read_csv(out/"E8_policy_selection.csv")
    p=picked.loc[picked.policy.str.startswith(("A_", "S4_"))]
    p.merge(by_fold,on=["fold_kind","fold","policy"],how="left").to_csv(out/"E7_ablation_eligibility.csv",index=False)
