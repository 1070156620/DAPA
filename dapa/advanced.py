"""DAPA E1–E8, with the resource recovery analysis separated from truth."""
from collections import defaultdict
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import COURSE_ID, hash_file, load_panel, prepared_extent, write_json
from .experiment import (B_TRANSFORMS, CRITERIA, T_STRICT, append, baseline_errors,
                         describe)
from .indicators import EPS, EXPECT, SCORES, base_indicators, fit_reference, score
from .provenance import SplitSimulator, certify, error_metrics
from .selection import make_course, revealed, rng, save, scenario_trials, validate
from .statistics import (compare, effect_size, group_set, holm, interval, logistic,
                         pct, random_effects, ranking_reference)
from .transforms import behavior


def recovery_experiments(panel, events, raw, baseline, local, shared, out, context, cfg, random_score):
    oracle=raw.canonical_resources.to_numpy(dtype=int)
    full=len(panel)
    ids=panel.index
    primary=context["window"]==cfg["main_window"] and context["cohort"]=="exposed"
    by_level={v:f"M{4-i}" for i,v in enumerate(cfg["mapping_levels"])}
    fractions=cfg["low_fractions"]
    base_ranks=ranking_reference(baseline,ids,[])
    resource_base=ranking_reference({"coverage":oracle},ids,fractions)["coverage"]
    actual=[group_set(oracle,ids,f)[0] for f in fractions]
    rows, decisions, rep_rows=[],[],[]
    z_scale=oracle.std()
    for mechanism in cfg["split_mechanisms"]:
        sim=SplitSimulator(panel,events,mechanism,rng(cfg["seed"],context,mechanism,"allocation"))
        student=defaultdict(lambda: np.zeros((3,full),dtype=float))
        students_drawn=defaultdict(int)
        with (out/"E4_evaluator_only_truth.jsonl").open("a",encoding="utf-8") as private:
            for case, recovery, truth, original in scenario_trials(
                    sim,cfg,cfg["seed"],{**context,"mechanism":mechanism}):
                private.write(json.dumps({**case,"eligible_parents":len(sim.eligible),
                                         "original_parent_ids":original.tolist(),
                                         "opaque_pair_ids":truth.tolist()}) + "\n")
                changed=raw.copy()
                changed["unique_resources"]=recovery.raw
                typed=recovery.type_breadth
                changed["activity_types"]=typed
                # Strong canonical baseline is an explicitly marked oracle in E2.
                changed_scores=score(changed,local,shared)
                changed_scores["random_score"]=random_score
                for name,before in baseline.items():
                    after=changed_scores[name]
                    measures,_,_=compare(before.to_numpy(),after.to_numpy(),ids,base_ranks[name],[])
                    rep_rows.append({**case,"score":name,"scope":"oracle_mapping" if name.startswith("canonical_")
                                     else "display_representation", **measures})
                # M0 is the reference that resolves the singleton identities as well.
                full_recovery=recovery.bounds(truth,0,fully_mapped=True)
                if not np.array_equal(full_recovery.estimate,oracle):
                    raise AssertionError("Complete mapping did not recover original resource coverage")
                for level,label in by_level.items():
                    count=revealed(len(truth),level)
                    verified=level==1.
                    public=recovery.bounds(truth[:count],len(truth)-count,fully_mapped=verified)
                    interval_metrics=error_metrics(oracle,public)
                    condition={**case,"condition":label,"mapping_fraction":level,
                               "selected_parents":len(truth),"revealed_pairs":count,
                               "unresolved_cap":len(truth)-count}
                    # Coverage error and rank error live on separate scales for R1/R2.
                    strategies=(
                        ("R0_display",recovery.raw,"coverage_count"),
                        ("R1_course_z",recovery.raw,"relative_resource_score"),
                        ("R2_type",typed,"activity_type_breadth"),
                        ("R3_disclosed",public.estimate,"coverage_count"),
                        ("R4_oracle",full_recovery.estimate,"coverage_count"),
                    )
                    state, tested, resolved=certify(recovery.obs,public,fractions,
                                                  cfg["joint_pairs"] if primary else 0)
                    for strategy,estimate,unit in strategies:
                        result, grp, delta=compare(oracle,estimate,ids,resource_base,fractions)
                        mae=np.mean(np.abs(estimate-oracle)) if unit=="coverage_count" else np.nan
                        std_error=np.nan
                        if strategy=="R1_course_z" and z_scale>EPS and estimate.std()>EPS:
                            target=(oracle-oracle.mean())/z_scale
                            z=(estimate-estimate.mean())/estimate.std()
                            std_error=np.mean(np.abs(z-target))
                        rows.append({**condition,"strategy":strategy,"score_unit":unit,"learners":full,
                                     "recovery_mae":mae,"standardized_score_error":std_error,
                                     "mean_rank_displacement":result["mean_rank_displacement"],
                                     "p95_rank_displacement":result["p95_rank_displacement"],
                                     "spearman":result["spearman"],
                                     **(interval_metrics if strategy=="R3_disclosed" else
                                        {k:np.nan for k in interval_metrics})})
                        for ix,g in enumerate(grp):
                            frac,marginal,joint=state[ix]
                            should=actual[ix]
                            assert frac==g["fraction"]
                            p0=marginal!=0
                            p1=joint!=0
                            false=np.sum(p1 & ((joint==1)!=should))
                            if false or np.sum(p0 & ((marginal==1)!=should)):
                                raise AssertionError("Certificate disagrees with the clean-oracle low group")
                            decisions.append({**condition,"strategy":strategy,**g,
                                "mean_rank_displacement":result["mean_rank_displacement"],
                                "p95_rank_displacement":result["p95_rank_displacement"],
                                "marginal_certified_fraction":p0.mean() if strategy=="R3_disclosed" else np.nan,
                                "shared_map_certified_fraction":p1.mean() if strategy=="R3_disclosed" else np.nan,
                                "shared_map_false_certainties":false if strategy=="R3_disclosed" else np.nan,
                                "joint_pairs_checked":tested if strategy=="R3_disclosed" else np.nan,
                                "joint_orders_resolved":resolved if strategy=="R3_disclosed" else np.nan})
                            if (primary and strategy=="R3_disclosed" and case["rate"]==.25 and
                                level in (0,.5,1) and frac==.20):
                                moved,_=group_set(estimate,ids,frac)
                                k=label
                                student[k][0]+=delta
                                student[k][1]+=(moved!=should)
                                student[k][2]+=p1
                                students_drawn[k]+=1
        for cond, data in student.items():
            save(out,"E5_learner_impact_25pct",pd.DataFrame({
                **context,"mechanism":mechanism,"condition":cond,"learner_id":ids,
                "trials":students_drawn[cond],"mean_rank_displacement":data[0]/students_drawn[cond],
                "fraction_membership_changes":data[1]/students_drawn[cond],
                "fraction_certified":data[2]/students_drawn[cond]}))
    save(out,"E2_granularity",rep_rows)
    save(out,"E4_recoverability",rows)
    save(out,"E5_decision_impact",decisions)


def behavior_checks(panel, events, baseline, local, shared, context, cfg, out):
    rows=[]
    for i,b in enumerate(B_TRANSFORMS):
        after,ids=behavior(panel,events,b,rng(cfg["seed"],context,"E3",b))
        shifted=score(base_indicators(panel,after),local,shared)
        shifted["random_score"]=baseline.random_score
        for name in baseline:
            parent=SCORES[name][1] if name!="random_score" else "constant"
            direction=EXPECT[parent][i]
            diff=(shifted.loc[ids,name]-baseline.loc[ids,name]).to_numpy()
            n=len(diff)
            response=np.mean(diff*direction>EPS) if n and direction in (-1,1) else np.nan
            false=np.mean(np.abs(diff)>EPS) if n and direction==0 else np.nan
            rows.append({**context,"behavior":b,"score":name,"expected":direction,"n":n,
                         "directional_rate":response,"false_response_rate":false,
                         "mean_signed_delta":diff.mean() if n else np.nan,
                         "mean_abs_delta":np.abs(diff).mean() if n else np.nan})
    save(out,"E3_behavior_response",rows)


def summarize(out,cfg):
    recover=pd.read_csv(out/"E4_recoverability.csv",dtype={"seed":"string"})
    groups=pd.read_csv(out/"E5_decision_impact.csv",dtype={"seed":"string"})
    conf=[]
    for source,measure,extra,dest in (
        (recover,["recovery_mae","unrestricted_mean_width","typed_binary_mean_width","typed_budget_mean_width"],
         [],"E4_course_summary"),
        (groups,["jaccard","replacement_rate","p95_rank_displacement","shared_map_certified_fraction"],["fraction"],
         "E5_course_summary")):
        dimensions=["presentation","window","cohort","mechanism","rate","condition","strategy",*extra]
        clustered=source.groupby(dimensions,as_index=False)[measure].mean()
        clustered.to_csv(out/f"{dest}.csv",index=False)
        for combo,part in clustered.groupby(dimensions[1:]):
            ctx=dict(zip(dimensions[1:],combo,strict=True))
            by_module=part.groupby(part.presentation.str.split("_").str[0])[measure].mean()
            for m in measure:
                b=interval(by_module[m],rng(cfg["seed"],dest,combo,m),cfg["bootstrap_repeats"])
                conf.append({"study":dest,**ctx,"metric":m,**b})
    save(out,"E6_module_bootstrap",conf)
    main=groups.loc[groups.window.eq(cfg["main_window"]) & groups.cohort.eq("exposed") &
                    groups.condition.eq("M2") & groups.fraction.eq(.20)]
    tests=[]
    for (mechanism,rate),part in main.groupby(["mechanism","rate"]):
        p=part.pivot_table(index="presentation",columns="strategy",values="jaccard")
        delta=p.R3_disclosed-p.R0_display
        effect=delta.groupby(delta.index.str.split("_").str[0]).mean()
        truth=stats.wilcoxon(effect).pvalue if (np.abs(effect)>EPS).any() else 1.0
        tests.append({"comparison":"R3_disclosed_minus_R0_display","mechanism":mechanism,"rate":rate,
                      "p":truth,**interval(effect,rng(cfg["seed"],mechanism,rate),cfg["bootstrap_repeats"])})
    save(out,"E6_paired_holm",[r | {"holm_p":h} for r,h in zip(tests,holm([v["p"] for v in tests]),strict=True)])
    assoc=pd.read_csv(out/"E6_course_criterion.csv")
    meta=[]
    for combo,p in assoc.groupby(["cohort","score","criterion","adjusted"]):
        q=p.loc[p.status.eq("ok")]
        ctx=dict(zip(["cohort","score","criterion","adjusted"],combo,strict=True))
        by_module=q.groupby(q.presentation.str.split("_").str[0]).beta.mean()
        meta.append({**ctx,**random_effects(q.beta,q.se),
                     **{f"module_{k}":v for k,v in interval(
                         by_module,rng(cfg["seed"],combo,"association"),cfg["bootstrap_repeats"]).items()}})
    save(out,"E6_criterion_meta",meta)


def cache_catalog(resources,p):
    return resources.loc[resources[COURSE_ID].eq(p),["id_site","activity_type"]].rename(
        columns={"id_site":"original","activity_type":"type"})


def run(cache, out, cfg, profile):
    required=[0.,.25,.50,.75,1.]
    if cfg.get("mapping_levels")!=required or not cfg.get("split_mechanisms") or not cfg.get("validation_folds"):
        raise ValueError("Advanced protocol requires fixed 0/25/50/75/100% disclosure and validation folds")
    if cfg["holdout_mechanism"] in cfg["split_mechanisms"] or cfg["holdout_mechanism"]=="stochastic":
        raise ValueError("Held-out mechanism must be absent from development")
    if not 0 <= cfg["deployed_mapping"] <= 1 or not 0 <= cfg["joint_pairs"]:
        raise ValueError("Invalid disclosure level or pair budget")
    audit=json.loads((cache/"audit.json").read_text(encoding="utf-8"))
    enroll=pd.read_csv(cache/"enrollments.csv")
    resources=pd.read_csv(cache/"resources.csv")
    if prepared_extent(cfg,enroll.module_presentation_length.max())>audit["cache_max_day_exclusive"]:
        raise ValueError("Rebuild cache for the requested windows")
    groups=list(enroll.groupby(COURSE_ID,sort=True))
    if len({p.split("_",1)[0] for p,_ in groups})<2:
        raise ValueError("Independent validation requires multiple modules")
    out.mkdir(parents=True,exist_ok=False)
    metadata={"protocol":"advanced","profile":profile,"status":"running","config":cfg,
              "input_audit":audit,"packages":{p:version(p) for p in ("numpy","scipy","pandas")},
              "python":platform.python_version(),
              "source_sha256":{p.name:hash_file(p) for p in Path(__file__).parent.glob("*.py")}}
    write_json(out/"run.json",metadata)
    pd.DataFrame([{"score":s,"group":f,"feature":parent,"representation":kind,
                   **dict(zip(B_TRANSFORMS,EXPECT[parent],strict=True))}
                  for s,(f,parent,kind) in SCORES.items()]+
                 [{"score":"random_score","group":"negative_control","feature":"fixed_random",
                   "representation":"raw",**dict(zip(B_TRANSFORMS,EXPECT["constant"],strict=True))}]
                 ).to_csv(out/"score_definitions.csv",index=False)
    main=cfg["main_window"]
    pool=defaultdict(list)
    # The cross-course descriptive comparator uses pooled unperturbed covariates.
    # Each E8 fold refits this reference on development learners only.
    pooled=[base_indicators(panel,events) for _,m in groups
            for panel,events,_ in [load_panel(cache,m,main,"exposed")] if len(panel)]
    shared=fit_reference(pd.concat(pooled))
    landmark={}
    labels=list(dict.fromkeys([main,*(f"{n}d" for n in cfg["fixed_days"])]))
    for window in labels:
        for cohort in ("exposed","full_window"):
            for p,m in groups:
                panel, events, flow=load_panel(cache,m,window,cohort)
                append(out,"flow",[flow])
                if not len(panel):
                    continue
                print(f"E1–E7 {window} {cohort} {p}",flush=True)
                ctx={"presentation":p,"window":window,"cohort":cohort}
                base=base_indicators(panel,events)
                local=fit_reference(base)
                scores=score(base,local,shared)
                # Random scores remain fixed in the same learner cohort throughout the audit.
                random_score=rng(cfg["seed"],ctx,"negative_control").random(len(panel))
                scores["random_score"]=random_score
                if cohort=="exposed":
                    describe(scores[list(SCORES)],panel,events,resources,ctx,out,pool if window==main else defaultdict(list))
                if window==main:
                    strict,_=baseline_errors(panel,events,scores[list(SCORES)],shared,ctx,cfg)
                    if any(not r["strict_pass"] for r in strict):
                        raise AssertionError("Strict equality violated")
                    save(out,"E2_strict",strict)
                    behavior_checks(panel,events,scores,local,shared,ctx,cfg,out)
                    save(out,"E6_course_criterion",[
                        {**ctx,"score":s,"criterion":c,"adjusted":adj,**logistic(panel,scores[s],c,adj)}
                        for s in scores for c in CRITERIA for adj in (False,True)])
                    if cohort=="full_window":
                        n=int(main[:-1])
                        eligible=panel.loc[panel.end.gt(n)]
                        if len(eligible):
                            landmark[p]=make_course(eligible,events.loc[events.user.isin(eligible.index)],
                                                    cache_catalog(resources,p),cfg,p)
                # Primary for both cohorts. Window sensitivity uses the actual exposure cohort.
                if window==main or cohort=="exposed":
                    recovery_experiments(panel,events,base,scores,local,shared,out,ctx,cfg,random_score)
    append(out,"effect",[{"score":s,"n_presentations":len(v),"kruskal_epsilon_squared":effect_size(v)}
                         for s,v in pool.items()])
    summarize(out,cfg)
    validate(landmark,cfg,out)
    write_json(out/"run.json",metadata | {"status":"complete"})
