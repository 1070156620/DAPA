"""Run E1–E7 on a frozen OULAD cache."""
from collections import defaultdict
from hashlib import blake2s
from importlib.metadata import version
import json
import math
import platform

import numpy as np
import pandas as pd
from scipy import stats

from .data import COURSE_ID, load_panel, prepared_extent, write_json
from .indicators import EPS, EXPECT, SCORES, base_indicators, fit_reference, score
from .statistics import (compare, effect_size, holm, interval, logistic, random_effects,
                         ranking_reference, score_association)
from .transforms import behavior, check_conservation, split_increments, split_representation, strict_representation

T_STRICT = ("T1", "T2", "T3", "T4")
B_TRANSFORMS = ("B1", "B2", "B3", "B4", "B5")
CRITERIA = ("completion", "pass_among_nonwithdrawn")
POLICIES = ("association_only", "stability_only", "dapa")
TABLES = {
    "flow": "E1_sample_flow.csv",
    "structure": "E1_course_structure.csv",
    "distribution": "E1_score_distributions.csv",
    "correlation": "E1_course_correlations.csv",
    "effect": "E1_cross_course_effect_sizes.csv",
    "representation": "E2_representation.csv",
    "response": "E3_behavior_response.csv",
    "group": "E4_group_impact.csv",
    "external": "E5_course_associations.csv",
    "meta": "E5_association_meta.csv",
    "links": "E5_audit_validity_relationship.csv",
    "robust": "E6_window_and_cohort_summary.csv",
    "summaries": "E6_paired_course_bootstrap.csv",
    "students": "E6_within_course_student_bootstrap.csv",
    "tests": "E6_paired_tests.csv",
    "ablation": "E6_audit_ablation.csv",
    "issues": "E6_audit_issues.csv",
    "selection": "E7_selection.csv",
    "heldout": "E7_heldout.csv",
    "heldout_ci": "E7_heldout_paired_bootstrap.csv",
}


def seed_number(base, *parts):
    key = json.dumps([base, *parts], separators=(",", ":")).encode()
    return int.from_bytes(blake2s(key, digest_size=8).digest(), "little")


def append(out, key, rows):
    if len(rows):
        path = out / TABLES[key]
        pd.DataFrame(rows).to_csv(path, index=False, mode="a", header=not path.exists())


def table(out, key):
    p = out / TABLES[key]
    return pd.read_csv(p, dtype={"split_seed": "string"}) if p.exists() else pd.DataFrame()


def windows(cfg):
    return list(dict.fromkeys([cfg["main_window"], *(f"{n}d" for n in cfg["fixed_days"]),
                               *(f"{p:.0%}len" for p in cfg["course_fractions"])]))


def choose_modules(enroll, cfg):
    modules = np.sort(enroll.code_module.unique())
    count = cfg["e7_holdout_modules"]
    if not 1 <= count < len(modules):
        raise ValueError("Choose an E7 holdout-module count strictly smaller than the dataset module count")
    rng = np.random.default_rng(cfg["selection_seed"])
    holdout = set(rng.choice(modules, count, replace=False))
    return sorted(set(modules)-holdout), sorted(holdout)


def primary_refs(cache, groups, train, cfg):
    # No held-out-module enrollment of the same learner contributes to the pooled reference.
    target_ids = {int(x) for _, meta in groups if meta.code_module.iat[0] not in train
                  for x in meta.id_student}
    reference_parts = []
    for _, meta in groups:
        if meta.code_module.iat[0] in train:
            candidates = set(meta.id_student) - target_ids
            panel, events, _ = load_panel(cache, meta, cfg["main_window"], "exposed", candidates)
            if len(panel):
                reference_parts.append(base_indicators(panel, events))
    if not reference_parts:
        raise ValueError("E7 development split has no eligible learners after overlap removal")
    return fit_reference(pd.concat(reference_parts)), target_ids


def describe(scores, panel, events, resources, context, out, pool):
    g = resources.loc[resources[COURSE_ID].eq(context["presentation"])]
    counts = g.activity_type.value_counts(dropna=False)
    rows = [{**context, "activity_type": kind, "resource_count_for_type": count,
             "catalog_resources": len(g), "catalog_types": g.activity_type.nunique(),
             "resources_accessed_in_window": events.original.nunique(), "active_learners": events.user.nunique(),
             "missing_both_weeks": (g.week_from.isna() & g.week_to.isna()).sum()}
            for kind, count in counts.items()]
    append(out, "structure", rows)
    for name in scores:
        pool[name].append(scores[name].to_numpy())
    append(out, "distribution", [
        {**context, "score": name, "family": SCORES[name][0], "n": len(v), "mean": v.mean(),
         "missing": v.isna().sum(), "sd": v.std(ddof=1), "min": v.min(), "p25": v.quantile(.25),
         "median": v.median(), "p75": v.quantile(.75), "max": v.max()}
        for name, v in scores.items()])
    corr = scores.corr(method="spearman")
    append(out, "correlation", [
        {**context, "score": a, "other_score": b, "spearman": corr.loc[a, b]}
        for a in scores for b in scores])


def baseline_errors(panel, events, scores, pooled_ref, context, cfg):
    ranks = ranking_reference(scores, panel.index, cfg["low_fractions"])
    course_ref = fit_reference(base_indicators(panel, events))
    rows, groups = [], []
    for t in T_STRICT:
        rng = np.random.default_rng(seed_number(cfg["seed"], context, t))
        changed = strict_representation(events, t, rng)
        check_conservation(events, changed)
        after = score(base_indicators(panel, changed), course_ref, pooled_ref)
        for name in scores:
            key = {**context, "transform": t, "rate": 0, "repeat": 0, "score": name,
                   "split_seed": "", "eligible_resources": 0, "selected_resources": 0}
            result, subgroups, _ = compare(scores[name].to_numpy(), after[name].to_numpy(),
                                           panel.index, ranks[name], cfg["low_fractions"])
            for criterion in CRITERIA:
                for field in ("before", "after", "change"):
                    result[f"{criterion}_rho_{field}"] = np.nan
            rows.append({**key, **result, "strict_pass": result["max_abs_score_change"] <= EPS})
            groups.extend({**key, **g} for g in subgroups)
    return rows, groups


def behavior_rows(panel, events, scores, course_ref, pooled_ref, context):
    rows = []
    for index, change in enumerate(B_TRANSFORMS):
        altered, ids = behavior(panel, events, change)
        after = score(base_indicators(panel, altered), course_ref, pooled_ref)
        for name, (_, parent, _) in SCORES.items():
            expected = EXPECT[parent][index]
            delta = (after.loc[ids, name] - scores.loc[ids, name]).to_numpy()
            n = len(delta)
            conform = int(np.sum(delta * expected > EPS)) if n and expected in (-1, 1) else 0
            unexpected = int(np.sum(np.abs(delta) > EPS)) if n and expected == 0 else 0
            rows.append({**context, "behavior": change, "score": name, "expected": expected,
                         "tested": n, "directional_successes": conform,
                         "directional_response_rate": conform / n if n and expected in (-1, 1) else np.nan,
                         "unexpected_responses": unexpected,
                         "false_response_rate": unexpected / n if n and expected == 0 else np.nan,
                         "mean_signed_delta": delta.mean() if n else np.nan,
                         "mean_abs_delta": np.abs(delta).mean() if n else np.nan})
    return rows


def split_trials(panel, events, base, scores, course_ref, pooled_ref, context, cfg, seed, map_path,
                 association=False, methods=None, student_bootstrap=False):
    targets = split_increments(panel, events)
    eligible = np.sort(targets.original.unique())
    n = len(panel)
    names = list(scores) if methods is None else list(methods)
    arrays = {name: scores[name].to_numpy() for name in names}
    fractions = cfg["low_fractions"]
    ranked = ranking_reference(arrays, panel.index, fractions)
    rows, groups, students = [], [], []
    # Verify the constructive split once for all possible resources. Disjoint subsets
    # inherit per-learner/day/original conservation and the distinct child labels.
    full = split_representation(events, eligible)
    check_conservation(events, full)
    native = base_indicators(panel, full)
    inc = np.bincount(targets.row.to_numpy(dtype=int), minlength=n)
    check = base.copy()
    check["unique_resources"] += inc
    if not np.allclose(native, check, atol=EPS, rtol=0):
        raise AssertionError("T5's count optimization differs from materialized full split")
    del full, native, check
    rho = {name: {c: score_association(panel, v, c) for c in CRITERIA}
           for name, v in arrays.items()} if association else {}
    with map_path.open("a", encoding="utf-8") as maps:
        for rate in cfg["split_rates"]:
            draw_count = math.ceil(rate * len(eligible))
            effects = {name: np.zeros(n) for name in names} if student_bootstrap else {}
            for rep in range(cfg["split_repeats"]):
                current = seed_number(seed, context, rate, rep)
                rng = np.random.default_rng(current)
                selected = np.sort(rng.choice(eligible, draw_count, replace=False))
                maps.write(json.dumps({**context, "rate": rate, "repeat": rep + 1, "split_seed": str(current),
                                       "selected_original_sites": selected.tolist()}) + "\n")
                add = np.bincount(targets.loc[targets.original.isin(selected), "row"].to_numpy(dtype=int),
                                  minlength=n)
                trial = base.copy()
                trial["unique_resources"] += add
                after = score(trial, course_ref, pooled_ref)
                for name in names:
                    key = {**context, "transform": "T5", "rate": rate, "repeat": rep + 1,
                           "score": name, "split_seed": str(current), "eligible_resources": len(eligible),
                           "selected_resources": draw_count}
                    values = after[name].to_numpy()
                    result, subgroups, displacement = compare(arrays[name], values, panel.index,
                                                               ranked[name], fractions)
                    if association:
                        for c in CRITERIA:
                            before = rho[name][c]
                            later = score_association(panel, values, c) if not np.array_equal(arrays[name], values) else before
                            result[f"{c}_rho_before"] = before
                            result[f"{c}_rho_after"] = later
                            result[f"{c}_rho_change"] = later - before
                    rows.append({**key, **result, "strict_pass": ""})
                    groups.extend({**key, **g} for g in subgroups)
                    if student_bootstrap:
                        effects[name] += displacement
            for name, effect in effects.items():
                rng = np.random.default_rng(seed_number(seed, context, rate, name, "learners"))
                students.append({**context, "rate": rate, "score": name, "metric": "mean_rank_displacement",
                                 **interval(effect / cfg["split_repeats"], rng, cfg["bootstrap_repeats"])})
    return rows, groups, students


def aggregate_uncertainty(out, cfg):
    rep = table(out, "representation")
    groups = table(out, "group")
    ext = table(out, "external")
    pair_ci, raw_means = [], []
    for df, metrics, extra in (
        (rep, ("mean_abs_score_change", "mean_rank_displacement", "p95_rank_displacement"), []),
        (groups, ("jaccard", "replacement_rate"), ["fraction"]),
    ):
        keys = ["window", "cohort", "transform", "rate", "score", *extra]
        for combo, part in df.groupby(keys, sort=True):
            context = dict(zip(keys, combo, strict=True))
            for m in metrics:
                by_course = part.groupby("presentation")[m].mean()
                by_module = by_course.groupby(by_course.index.str.split("_").str[0]).mean()
                for unit, data in [("presentation", by_course), ("module", by_module)]:
                    rng = np.random.default_rng(seed_number(cfg["seed"], context, m, unit))
                    pair_ci.append({**context, "metric": m, "unit": unit,
                                    **interval(data, rng, cfg["bootstrap_repeats"])})
                raw_means.extend({**context, "presentation": p, "metric": m, "mean": v}
                                 for p, v in by_course.items())
    append(out, "robust", raw_means)
    append(out, "summaries", pair_ci)
    # T5 Monte Carlo CIs over independent resource draws for each course.
    split = rep.loc[rep["transform"].eq("T5")]
    trial_ci = []
    keys = ["presentation", "window", "cohort", "rate", "score"]
    for combo, part in split.groupby(keys, sort=True):
        v = part.mean_rank_displacement.to_numpy()
        lo, hi = (stats.t.interval(.95, len(v)-1, loc=v.mean(), scale=v.std(ddof=1)/np.sqrt(len(v)))
                  if len(v) > 1 and np.std(v) > EPS else
                  (v.mean(), v.mean()) if len(v) > 1 else (np.nan,np.nan))
        trial_ci.append(dict(zip(keys, combo, strict=True)) | {
            "n_draws": len(v), "mean": v.mean(), "ci_lo": max(0,lo) if np.isfinite(lo) else lo,
            "ci_hi": min(1,hi) if np.isfinite(hi) else hi})
    pd.DataFrame(trial_ci).to_csv(out / "E2_t5_draw_uncertainty.csv", index=False)

    primary = (split.window.eq(cfg["main_window"]) & split.cohort.eq("exposed"))
    tests = []
    # Planned paired contrasts against the baseline with primary metric rank shift.
    for rate, part in split.loc[primary & split.score.isin(["unique_resources", "canonical_resources"])].groupby("rate"):
        wide = part.pivot_table(index="presentation", columns="score", values="mean_rank_displacement")
        delta = (wide.unique_resources - wide.canonical_resources).dropna()
        p = float(stats.wilcoxon(delta).pvalue) if len(delta) and np.any(np.abs(delta) > EPS) else 1.
        rng = np.random.default_rng(seed_number(cfg["seed"], "contrast", rate))
        tests.append({"rate": rate, "comparison": "raw_minus_canonical_resources", "p": p,
                      **interval(delta, rng, cfg["bootstrap_repeats"])})
    adjusted = holm([r["p"] for r in tests])
    append(out, "tests", [r | {"holm_p": p} for r,p in zip(tests, adjusted, strict=True)])

    if len(ext):
        meta = []
        for combo, part in ext.groupby(["window", "cohort", "criterion", "adjusted", "score"]):
            ok = part.loc[part.status.eq("ok")]
            d = dict(zip(["window","cohort","criterion","adjusted","score"], combo, strict=True))
            module = ok.groupby(ok.presentation.str.split("_").str[0]).beta.mean()
            rng = np.random.default_rng(seed_number(cfg["seed"], d, "association_modules"))
            ci = interval(module, rng, cfg["bootstrap_repeats"])
            meta.append(d | random_effects(ok.beta, ok.se) | {f"module_boot_{k}":v for k,v in ci.items()})
        append(out, "meta", meta)
        link_data = pd.DataFrame(meta)
        link_data = link_data.loc[link_data.cohort.eq("exposed") & link_data.adjusted]
        shift = split.loc[primary].groupby("score").mean_rank_displacement.mean()
        drift = (split.loc[primary].groupby("score")[[f"{c}_rho_change" for c in CRITERIA]]
                 .agg(lambda v: v.abs().mean()))
        link_data = link_data.join(shift, on="score").join(drift, on="score")
        append(out, "links", link_data)
        links = []
        for name, sub in link_data.groupby("criterion"):
            paired = sub[["mean_rank_displacement","i_squared"]].dropna()
            links.append({"criterion":name, "scores":len(paired),
                          "spearman": (stats.spearmanr(paired.iloc[:,0], paired.iloc[:,1]).statistic
                                       if len(paired)>2 and paired.nunique().min() > 1 else np.nan)})
        pd.DataFrame(links).to_csv(out / "E5_descriptive_score_family_relationship.csv", index=False)


def ablation_report(out, cfg):
    rep = table(out,"representation")
    g = table(out,"group")
    res = table(out,"response")
    raw = table(out,"distribution")
    ext = table(out,"external")
    def primary(df):
        return df.loc[df.window.eq(cfg["main_window"]) & df.cohort.eq("exposed")]
    issues = []
    def record(df, mask, stage, issue, identification):
        for item in df.loc[mask, identification].drop_duplicates().to_dict("records"):
            issues.append({"first_detectable_stage":stage,"issue":issue,**item})
    if len(raw):
        raw = primary(raw)
        record(raw, raw.sd.le(EPS), 0, "constant_score", ["presentation","score"])
    rep = primary(rep)
    strict = rep.loc[rep["transform"].isin(T_STRICT)]
    record(strict, strict.max_abs_score_change.gt(EPS), 1, "strict_invariance_failed", ["presentation","score"])
    grain = rep.loc[rep["transform"].eq("T5")]
    record(grain, grain.mean_rank_displacement.gt(EPS), 2, "t5_rank_changed", ["presentation","score"])
    g = primary(g)
    record(g, g["transform"].eq("T5") & g.replacement_rate.gt(EPS), 2, "t5_group_changed", ["presentation","score"])
    if len(res):
        res = primary(res)
        record(res, res.expected.isin([-1,1]) & res.tested.gt(res.directional_successes),
               3, "missed_direction", ["presentation","score","behavior"])
        record(res, res.expected.eq(0) & res.unexpected_responses.gt(0),
               3, "unexpected_response", ["presentation","score","behavior"])
    if len(ext):
        ext = primary(ext)
        for (name, c), part in ext.loc[ext.adjusted & ext.status.eq("ok")].groupby(["score","criterion"]):
            if part.beta.min() < 0 < part.beta.max():
                issues.append({"first_detectable_stage":4, "issue":"association_direction_varies",
                               "presentation":"across_presentations","score":name,"criterion":c})
    append(out,"issues",issues)
    append(out,"ablation",[
        {"stage": f"A{stage}", "issues_detected":sum(r["first_detectable_stage"] <= stage for r in issues),
         "fraction_of_detected_issues": sum(r["first_detectable_stage"] <= stage for r in issues)/len(issues)
                                         if issues else np.nan}
        for stage in range(5)])


def select_and_test(cache, groups, train, holdout, pooled_ref, target_ids, out, cfg):
    dev_stats = defaultdict(list)
    dev_stability = defaultdict(list)
    dev_rules = defaultdict(lambda: {"strict": True, "directional_trials": 0,
                                     "directions_missed": 0, "unexpected_responses": 0})
    for p, meta in groups:
        if meta.code_module.iat[0] not in train:
            continue
        panel, events, flow = load_panel(cache, meta, cfg["main_window"], "exposed",
                                         set(meta.id_student) - target_ids)
        if not len(panel):
            continue
        ctx = {"presentation":p, "window":cfg["main_window"], "cohort":"e7_development"}
        base = base_indicators(panel, events)
        ref = fit_reference(base)
        scores = score(base, ref, pooled_ref)
        strict, _ = baseline_errors(panel, events, scores, pooled_ref, ctx, cfg)
        for row in strict:
            dev_rules[row["score"]]["strict"] &= row["strict_pass"]
        for row in behavior_rows(panel, events, scores, ref, pooled_ref, ctx):
            rule = dev_rules[row["score"]]
            if row["expected"] in (-1,1):
                rule["directional_trials"] += row["tested"]
                rule["directions_missed"] += row["tested"] - row["directional_successes"]
            rule["unexpected_responses"] += row["unexpected_responses"]
        for name, values in scores.items():
            rho = score_association(panel, values, "completion")
            if np.isfinite(rho):
                dev_stats[name].append(rho)
        rep, _, _ = split_trials(panel, events, base, scores, ref, pooled_ref, ctx, cfg,
                                 cfg["selection_seed"], out / "E7_development_split_manifest.jsonl")
        rep = pd.DataFrame(rep)
        for name, val in rep.groupby("score").mean_rank_displacement.mean().items():
            dev_stability[name].append(val)
    candidate_rows = []
    for name in SCORES:
        rho = dev_stats.get(name, [])
        stability = dev_stability.get(name, [])
        rule = dev_rules[name]
        qualified = (rule["strict"] and rule["directional_trials"] > 0
                     and rule["directions_missed"] == rule["unexpected_responses"] == 0
                     and len(rho) > 0 and np.mean(rho) > EPS)
        candidate_rows.append({"score":name, "mean_dev_completion_rho":np.mean(rho) if rho else np.nan,
                               "mean_dev_rank_displacement":np.mean(stability) if stability else np.nan,
                               "dev_presentations":len(stability), "dev_valid_completion_presentations":len(rho),
                               "eligible_dapa": qualified, **rule})
    pd.DataFrame(candidate_rows).to_csv(out/"E7_development_candidates.csv", index=False)
    valid = [r for r in candidate_rows if np.isfinite(r["mean_dev_completion_rho"])]
    stable = [r for r in candidate_rows if np.isfinite(r["mean_dev_rank_displacement"])]
    def rank_order(r):
        return (-r["mean_dev_completion_rho"],r["score"])
    def stability_order(r):
        return (r["mean_dev_rank_displacement"],r["score"])
    association = min(valid,key=rank_order)["score"] if valid else None
    stability = min(stable,key=stability_order)["score"] if stable else None
    eligible = [r for r in stable if r["eligible_dapa"]]
    dapa = min(eligible,key=lambda r:(stability_order(r)[0],*rank_order(r)))["score"] if eligible else None
    chosen = dict(zip(POLICIES, (association, stability, dapa), strict=True))
    append(out,"selection",[{"policy":label,"score":s,"status":"selected" if s else "no_eligible_score"}
                            for label,s in chosen.items()])
    source_ids = set().union(*(set(meta.id_student) for _, meta in groups if meta.code_module.iat[0] in train))
    write_json(out/"E7_protocol.json", {
        "development_modules": train, "heldout_modules": holdout, "heldout_learner_ids": len(target_ids),
        "shared_learner_ids_removed_from_development": len(source_ids & target_ids),
        "development_perturbation_seed":cfg["selection_seed"],"test_perturbation_seed":cfg["test_seed"],
        "criterion":"completion","dapa_rule":"All strict and specified response checks; positive mean development completion association; minimize mean rank displacement, then maximize association.",
    })
    tested = sorted({s for s in chosen.values() if s})
    if not tested:
        return
    for p, meta in groups:
        if meta.code_module.iat[0] not in holdout:
            continue
        panel, events, _ = load_panel(cache, meta, cfg["main_window"], "exposed")
        if not len(panel):
            continue
        ctx = {"presentation":p, "window":cfg["main_window"], "cohort":"e7_heldout"}
        base = base_indicators(panel, events)
        ref = fit_reference(base)
        scores = score(base, ref, pooled_ref)
        rep, group, _ = split_trials(panel, events, base, scores, ref, pooled_ref, ctx, cfg,
                                       cfg["test_seed"], out/"E7_test_split_manifest.jsonl",
                                       association=True, methods=tested)
        keys = ["presentation", "window", "cohort", "transform", "rate", "repeat", "score",
                "split_seed", "eligible_resources", "selected_resources"]
        joined = pd.DataFrame(group).merge(pd.DataFrame(rep), on=keys, validate="many_to_one")
        policy_map = pd.DataFrame([{"policy":lab,"score":s} for lab,s in chosen.items() if s])
        rows = joined.merge(policy_map,on="score",validate="many_to_many")
        append(out,"heldout",rows)
    held = table(out,"heldout")
    if len(held):
        items = []
        metrics = ["mean_rank_displacement","jaccard","completion_rho_change",
                   "pass_among_nonwithdrawn_rho_change"]
        for (rate, fraction), sub in held.groupby(["rate","fraction"]):
            for m in metrics:
                pivot = sub.pivot_table(index="presentation",columns="policy",values=m)
                for a in ("association_only","stability_only"):
                    if {"dapa",a} <= set(pivot):
                        d = (pivot.dapa - pivot[a]).dropna()
                        for unit, v in [("presentation",d),("module",d.groupby(d.index.str.split("_").str[0]).mean())]:
                            rng = np.random.default_rng(seed_number(cfg["test_seed"], rate, fraction, m, a, unit))
                            items.append({"rate":rate,"fraction":fraction,"metric":m,"unit":unit,
                                          "contrast":f"dapa_minus_{a}",**interval(v,rng,cfg["bootstrap_repeats"])})
        append(out,"heldout_ci",items)


def run(cache, out, cfg, profile):
    audit = json.loads((cache/"audit.json").read_text(encoding="utf-8"))
    enroll = pd.read_csv(cache/"enrollments.csv")
    if prepared_extent(cfg, enroll.module_presentation_length.max()) > audit["cache_max_day_exclusive"]:
        raise ValueError("Prepared data do not cover the configured windows. Prepare a new cache.")
    resources = pd.read_csv(cache/"resources.csv")
    groups = list(enroll.groupby(COURSE_ID, sort=True))
    train, holdout = choose_modules(enroll,cfg)
    pooled_ref, target_ids = primary_refs(cache, groups, train, cfg)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"run.json", {"profile":profile,"config":cfg,"cache":str(cache.resolve()),
                               "input_audit":audit,"python":platform.python_version(),
                               "packages": {p: version(p) for p in ("pandas", "numpy", "scipy")},
                               "status":"running"})
    pd.DataFrame([{"score":s,"group":g,"feature":parent,"representation":kind,
                   **dict(zip(B_TRANSFORMS, EXPECT[parent], strict=True))}
                  for s,(g,parent,kind) in SCORES.items()]).to_csv(out/"score_definitions.csv",index=False)
    regimes = [(w,c) for w in windows(cfg) for c in ("exposed","full_window")]
    pool = defaultdict(list)
    for window, cohort in regimes:
        for p, meta in groups:
            print(f"{window} {cohort} {p}",flush=True)
            panel, events, flow = load_panel(cache,meta,window,cohort)
            append(out,"flow",[flow])
            if not len(panel):
                continue
            ctx = {"presentation":p,"window":window,"cohort":cohort}
            base = base_indicators(panel,events)
            ref = fit_reference(base)
            scores = score(base,ref,pooled_ref)
            main = window == cfg["main_window"]
            if main and cohort == "exposed":
                describe(scores,panel,events,resources,ctx,out,pool)
                rows, gr = baseline_errors(panel,events,scores,pooled_ref,ctx,cfg)
                append(out,"representation",rows)
                append(out,"group",gr)
                if any(not row["strict_pass"] for row in rows):
                    raise AssertionError(f"Strict invariance failed for {p}; see E2_representation.csv")
                append(out,"response",behavior_rows(panel,events,scores,ref,pooled_ref,ctx))
            if main:
                append(out,"external",[
                    {**ctx,"score":name,"criterion":c,"adjusted":adjust,
                     **logistic(panel,scores[name],c,adjust)}
                    for name in scores for c in CRITERIA for adjust in (False,True)])
            rows, gr, pts = split_trials(panel,events,base,scores,ref,pooled_ref,ctx,cfg,cfg["seed"],
                                         out/"E2_t5_split_manifest.jsonl",association=True,
                                         student_bootstrap=main and cohort == "exposed")
            append(out,"representation",rows)
            append(out,"group",gr)
            append(out,"students",pts)
    append(out,"effect",[{"score":n,"n_presentations":len(v),"kruskal_epsilon_squared":effect_size(v)}
                         for n,v in pool.items()])
    aggregate_uncertainty(out,cfg)
    ablation_report(out,cfg)
    select_and_test(cache,groups,train,holdout,pooled_ref,target_ids,out,cfg)
    metadata=json.loads((out/"run.json").read_text(encoding="utf-8"))
    write_json(out/"run.json",metadata | {"status":"complete"})
