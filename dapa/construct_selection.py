"""E8-C: held-out indicator choice for a fixed original-resource-count construct."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .__main__ import config
from .data import COURSE_ID, hash_file, load_panel, write_json
from .experiment import B_TRANSFORMS, CRITERIA, T_STRICT
from .indicators import EPS, EXPECT
from .provenance import SplitSimulator, certify
from .selection import choose, folds, revealed, rng, save, scenario_trials
from .statistics import group_set, interval, pct, score_association
from .transforms import behavior, strict_representation


POLICIES = ("S1_association", "S2_stability", "S3_response", "S4_DAPA")
CANDIDATES = ("display_count", "z_display_count", "mapped_resources", "typed_interval_midpoint")
LEVELS = (0., .25, .5, .75, 1.)
SPLIT_RATE = .25
GROUP_FRACTION = .20
METRICS = ("recovery_mae", "mean_rank_displacement", "p95_rank_displacement", "jaccard",
           "replacement_rate", "completion_rho", "pass_among_nonwithdrawn_rho")
KEYS = ["fold", "mapping_fraction"]


def z_score(values, mean, std):
    return (values - mean) / std if std > EPS else np.zeros(len(values))


def original_count(events, ids):
    return events.groupby("user").original.nunique().reindex(ids, fill_value=0).to_numpy()


def candidate_scores(recovery, public_pairs, complete):
    """Only the visible incidence, activity types and disclosed links enter here."""
    # This trivial cap follows from the number of visible IDs. It does not encode
    # the number of hidden aliases and cannot tighten the type-only bound.
    cap = len(recovery.obs.types) // 2
    bounds = recovery.bounds(public_pairs, cap, fully_mapped=complete)
    visible = recovery.raw
    midpoint = (bounds.binary_low + bounds.estimate) / 2
    # Each tuple contains a score for ranking and its estimate in resource units.
    # Inverting within-batch z scores gives back the display counts.
    return {
        "display_count": (visible, visible),
        "z_display_count": (z_score(visible, visible.mean(), visible.std()), visible),
        "mapped_resources": (bounds.estimate, bounds.estimate),
        "typed_interval_midpoint": (midpoint, midpoint),
    }, bounds


def reference_scores(events, ids, normalizer):
    display = events.groupby("user").site.nunique().reindex(ids, fill_value=0).to_numpy()
    original = original_count(events, ids)
    # The clean reference has verified identities. Its feasible interval degenerates.
    return dict(zip(CANDIDATES, (display, z_score(display, *normalizer), original, original),
                    strict=True))


def clean_contracts(panel, events, catalog, cfg, phase, presentation):
    """Check the score semantics against the unperturbed, known-identity reference."""
    ids = panel.index
    count = original_count(events, ids)
    normalizer = count.mean(), count.std()
    baseline = reference_scores(events, ids, normalizer)
    strict_error = dict.fromkeys(CANDIDATES, 0.)
    for name in T_STRICT:
        changed = strict_representation(events, name, rng(cfg["seed"], presentation, "E8", name))
        for score, values in reference_scores(changed, ids, normalizer).items():
            strict_error[score] = max(strict_error[score], np.max(np.abs(values - baseline[score])))

    seed = cfg["selection_seed" if phase == "development" else "test_seed"]
    probes = []
    for name, expected in zip(B_TRANSFORMS, EXPECT["canonical_resources"], strict=True):
        changed, eligible = behavior(
            panel, events, name, rng(seed, presentation, "behavior", name), catalog=catalog
        )
        if not len(eligible):
            continue
        positions = ids.get_indexer(eligible)
        assert np.all(positions >= 0)
        shifted = reference_scores(changed, ids, normalizer)
        for score, values in shifted.items():
            delta = values[positions] - baseline[score][positions]
            compliant = delta * expected > EPS if expected else np.abs(delta) <= EPS
            probes.append({"score": score, "probe": name, "expected": expected,
                           "n": len(eligible), "fail": int((~compliant).sum())})
    return [{"score": s, "strict_max_error": v} for s, v in strict_error.items()], probes


def measure(panel, oracle, oracle_rank, bottom, values, count, associations):
    drift = np.abs(pct(values) - oracle_rank)
    selected, _ = group_set(values, panel.index, GROUP_FRACTION)
    intersection = (bottom & selected).sum()
    return {
        "recovery_mae": np.mean(np.abs(count - oracle)),
        "mean_rank_displacement": drift.mean(),
        "p95_rank_displacement": np.quantile(drift, .95),
        "jaccard": intersection / (bottom | selected).sum(),
        "replacement_rate": 1 - intersection / bottom.sum(),
        **{f"{key}_rho": value for key, value in associations.items()},
    }, selected


def simulate(panel, events, context, presentation, phase, cfg):
    oracle = original_count(events, panel.index)
    oracle_rank = pct(oracle)
    bottom, _ = group_set(oracle, panel.index, GROUP_FRACTION)
    if phase == "development":
        seed = cfg["selection_seed"]
        mechanism = "stochastic"
        allocation = rng(seed, context, presentation, "allocation")
    else:
        seed = cfg["test_seed"]
        mechanism = cfg["holdout_mechanism"]
        allocation = rng(seed, context, presentation, mechanism, "allocation")
    simulator = SplitSimulator(panel, events, mechanism, allocation)
    scenario = {**context, "phase": phase, "presentation": presentation, "mechanism": mechanism}
    observations, certificates = [], []
    for trial, recovery, hidden, _ in scenario_trials(simulator, cfg, seed, scenario):
        for level in LEVELS:
            shown = revealed(len(hidden), level)
            # At 100% the protocol additionally verifies that all unpaired IDs are singletons.
            public = hidden[:shown].copy()
            scores, bounds = candidate_scores(recovery, public, complete=level == 1.)
            if not np.all((bounds.binary_low <= oracle) & (oracle <= bounds.estimate)):
                raise AssertionError("The typed interval excluded the original resource count")
            fields = {**trial, "mapping_fraction": level, "revealed_pairs": shown,
                      "learners": len(panel)}
            if phase == "test":
                decision = certify(recovery.obs, bounds, [GROUP_FRACTION], 0)[0][0][1]
                certified = decision != 0
                false_count = int(np.sum(certified & ((decision == 1) != bottom)))
                if false_count:
                    raise AssertionError("Marginal certificate contradicted the reference group")
                certificates.append({**fields, "certified_membership": certified.mean(),
                                     "false_certifications": false_count,
                                     "mean_interval_width": (bounds.estimate-bounds.binary_low).mean()})
            for name, (values, count) in scores.items():
                criteria = CRITERIA if phase == "test" else ("completion",)
                associations = {c: score_association(panel, values, c) for c in criteria}
                metrics, selected = measure(
                    panel, oracle, oracle_rank, bottom, values, count, associations
                )
                if phase == "test":
                    metrics["agreement_among_certified"] = (
                        (selected[certified] == (decision[certified] == 1)).mean()
                        if certified.any() else np.nan
                    )
                observations.append({**fields, "score": name, **metrics})
    return observations, certificates


def development_choices(observations, strict, probes):
    evidence = pd.DataFrame(observations)
    # First average repeated instances within presentation, then weight presentations equally.
    columns = ["mean_rank_displacement", "jaccard", "completion_rho", "recovery_mae"]
    means = evidence.groupby(["mapping_fraction", "score", "presentation"])[columns].mean()
    means = means.groupby(level=["mapping_fraction", "score"]).mean()
    strict = pd.DataFrame(strict).groupby("score").strict_max_error.max()
    probes = pd.DataFrame(probes)
    if probes.empty:
        probes = pd.DataFrame(columns=["score", "expected", "probe", "n", "fail"])
    required = {name for name, d in zip(B_TRANSFORMS, EXPECT["canonical_resources"], strict=True)
                if d != 0}
    selections, candidates = [], []
    for level, scores in means.groupby(level="mapping_fraction"):
        pool = []
        for (_, name), row in scores.iterrows():
            checks = probes.loc[probes.score.eq(name)]
            direction = checks.loc[checks.expected.ne(0)]
            neutral = checks.loc[checks.expected.eq(0)]
            total = direction.n.sum()
            pool.append({
                "score": name, "rank_shift": row.mean_rank_displacement, "jaccard": row.jaccard,
                "rho": row.completion_rho, "development_mae": row.recovery_mae,
                "response": 1-direction.fail.sum()/total if total else np.nan,
                "unexpected": int(neutral.fail.sum()), "strict": bool(strict[name] <= EPS),
                "response_pass": bool(total and direction.fail.sum() == 0
                                      and neutral.fail.sum() == 0
                                      and required <= set(direction.probe)),
            })
        candidates.extend({"mapping_fraction": level, **row} for row in pool)
        for rule in POLICIES:
            selected, frontier = choose(pool, rule)
            selections.append({"mapping_fraction": level, "policy": rule, "score": selected,
                               "status": "selected" if selected else "no_eligible_score",
                               "pareto_scores": "|".join(sorted(frontier))})
    return selections, candidates


def summarize(out, cfg):
    selected = pd.read_csv(out/"policy_selection.csv")
    candidates = pd.read_csv(out/"test_candidates.csv", dtype={"seed": "string"})
    metrics = [*METRICS, "agreement_among_certified"]
    per_course = candidates.groupby(KEYS+["score", "presentation"], as_index=False)[metrics].mean()
    per_fold = per_course.groupby(KEYS+["score"], as_index=False)[metrics].mean()
    per_fold.to_csv(out/"candidate_results_by_module.csv", index=False)
    # Keep non-selection explicitly in the result, with undefined performance.
    judged = selected.merge(per_fold, on=KEYS+["score"], how="left", validate="many_to_one")
    judged.to_csv(out/"policy_results_by_module.csv", index=False)
    results, contrasts = [], []
    for level, group in judged.groupby("mapping_fraction"):
        for policy, rows in group.groupby("policy"):
            for name in metrics:
                v = interval(rows[name], rng(cfg["test_seed"], "E8C", level, policy, name),
                             cfg["bootstrap_repeats"])
                results.append({"mapping_fraction": level, "policy": policy, "metric": name,
                                "folds_total": len(rows), "folds_selected": int(rows.score.notna().sum()),
                                **v})
        for name in metrics:
            table = group.pivot(index="fold", columns="policy", values=name)
            for policy in POLICIES[:-1]:
                v = interval(table.S4_DAPA-table[policy], rng(cfg["test_seed"], "paired E8C",
                             level, policy, name), cfg["bootstrap_repeats"])
                contrasts.append({"mapping_fraction": level, "comparison": f"S4_DAPA_minus_{policy}",
                                  "metric": name, **v})
    save(out, "policy_results", results)
    save(out, "paired_module_bootstrap", contrasts)

    cert = pd.read_csv(out/"membership_certificates.csv")
    cols = ["certified_membership", "mean_interval_width"]
    fold_cert = cert.groupby(KEYS+["presentation"])[cols].mean().groupby(level=KEYS).mean()
    fold_cert["false_certifications"] = cert.groupby(KEYS).false_certifications.sum()
    fold_cert.to_csv(out/"certification_by_module.csv")
    probe_file = out/"behavior_contracts.csv"
    tests = (pd.read_csv(probe_file) if probe_file.exists() else pd.DataFrame(
        columns=["phase", "fold", "score", "probe", "expected", "n", "fail"]
    ))
    tests = tests.loc[tests.phase.eq("test")].merge(selected.loc[selected.score.notna()],
                                                   on=["fold", "score"], how="inner")
    b = tests.groupby(KEYS+["policy", "probe", "expected"], as_index=False)[["n","fail"]].sum()
    b["conformity"] = 1-b.fail/b.n
    b.to_csv(out/"heldout_behavior_by_module.csv", index=False)


def run(cache, out, config_path, profile):
    cfg = config(config_path, profile)
    if cfg["main_window"] != "56d" or cfg["holdout_mechanism"] != "day_routing":
        raise ValueError("E8-C reuses the 56-day and day-routing settings of the original E8")
    if (out.resolve() == cache.resolve() or cache.resolve() in out.resolve().parents):
        raise ValueError("Use a new output directory outside the cache")
    cfg["split_rates"] = [SPLIT_RATE]
    cfg["mapping_levels"] = list(LEVELS)
    enroll = pd.read_csv(cache/"enrollments.csv")
    resource = pd.read_csv(cache/"resources.csv")
    audit = json.loads((cache/"audit.json").read_text(encoding="utf-8"))
    module_data, inputs = {}, {}
    for presentation, records in enroll.groupby(COURSE_ID, sort=True):
        panel, events, _ = load_panel(cache, records, "56d", "full_window")
        panel = panel.loc[panel.end.gt(56)]
        if panel.empty:
            continue
        catalog = resource.loc[resource[COURSE_ID].eq(presentation), ["id_site", "activity_type"]]
        catalog = catalog.rename(columns={"id_site": "original", "activity_type": "type"})
        inputs[presentation] = (panel, events.loc[events.user.isin(panel.index)], catalog)
        # folds only needs the set of enrolled learner IDs per presentation.
        module_data[presentation] = SimpleNamespace(panel=panel)
    if len({p.split("_", 1)[0] for p in module_data}) < 2:
        raise ValueError("At least two OULAD modules with eligible learners are required")

    out.mkdir(parents=True, exist_ok=False)
    metadata = {"protocol": "E8_construct_constrained", "status": "running", "profile": profile,
                "config": cfg, "group_fraction": GROUP_FRACTION, "cohort": "56d_landmark",
                "candidate_names": CANDIDATES, "input_audit": audit,
                "source_sha256": {f.name: hash_file(f) for f in Path(__file__).parent.glob("*.py")}}
    write_json(out/"run.json", metadata)
    for _, fold, training, testing, test_ids in folds(module_data, ["module"]):
        print(f"E8-C module {fold}", flush=True)
        ctx = {"fold_kind": "module", "fold": fold}
        evidence, checks, responses = [], [], []
        used_ids = set()
        for presentation in training:
            panel, logs, catalog = inputs[presentation]
            panel = panel.loc[~panel.index.isin(test_ids)]
            if panel.empty:
                continue
            logs = logs.loc[logs.user.isin(panel.index)]
            used_ids.update(panel.index)
            strict, probes = clean_contracts(panel, logs, catalog, cfg, "development", presentation)
            checks.extend(strict)
            responses.extend({**ctx, "phase": "development", "presentation": presentation, **probe}
                             for probe in probes)
            records, _ = simulate(panel, logs, ctx, presentation, "development", cfg)
            evidence.extend(records)
        if not used_ids or used_ids & test_ids:
            raise AssertionError("Invalid development learner roster")
        selected, candidates = development_choices(evidence, checks, responses)
        save(out, "policy_selection", [{**ctx, **row} for row in selected])
        save(out, "development_candidates", [{**ctx, **row} for row in candidates])
        save(out, "behavior_contracts", responses)
        save(out, "fold_manifest", [{
            **ctx, "development_presentations": "|".join(training),
            "test_presentations": "|".join(testing), "development_unique_ids": len(used_ids),
            "test_unique_ids": len(test_ids), "post_split_overlap": len(used_ids & test_ids),
        }])
        for presentation in testing:
            panel, events, catalog = inputs[presentation]
            _, probes = clean_contracts(panel, events, catalog, cfg, "test", presentation)
            save(out, "behavior_contracts",
                 [{**ctx, "phase": "test", "presentation": presentation, **row} for row in probes])
            rows, certificates = simulate(panel, events, ctx, presentation, "test", cfg)
            save(out, "test_candidates", rows)
            save(out, "membership_certificates", certificates)

    summarize(out, cfg)
    write_json(out/"run.json", metadata | {"status": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/oulad"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "main"), default="main")
    args = parser.parse_args()
    try:
        run(args.cache, args.out, args.config, args.profile)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
