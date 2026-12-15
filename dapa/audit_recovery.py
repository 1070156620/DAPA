"""Check the archived E4/E5 results and replay a fixed subset from the OULAD cache."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .construct_selection import original_count
from .data import COURSE_ID, hash_file, load_panel
from .provenance import SplitSimulator, certify, error_metrics
from .selection import revealed, rng, scenario_trials


TRIAL_KEYS = ["presentation", "window", "cohort", "mechanism", "rate", "repeat"]
BOUND_NAMES = ("unrestricted", "typed_binary", "typed_budget")
CODE = ("advanced.py", "data.py", "indicators.py", "provenance.py",
        "selection.py", "statistics.py", "transforms.py")


def archived_results(out, cfg):
    columns = TRIAL_KEYS + ["seed", "condition", "mapping_fraction", "strategy",
                            "selected_parents", "revealed_pairs", "unresolved_cap", "recovery_mae"]
    for name in BOUND_NAMES:
        columns.extend(f"{name}_{suffix}" for suffix in ("coverage", "mean_width"))
    recover = pd.read_csv(out/"E4_recoverability.csv", usecols=columns, dtype={"seed": "string"})
    r3 = recover.loc[recover.strategy.eq("R3_disclosed")].copy()
    coverage = [f"{name}_coverage" for name in BOUND_NAMES]
    widths = [f"{name}_mean_width" for name in BOUND_NAMES]
    if not (r3[coverage].eq(1).all().all()
            and r3[widths[0]].ge(r3[widths[1]]).all()
            and r3[widths[1]].ge(r3[widths[2]]).all()):
        raise ValueError("Archived interval coverage or width order failed")
    complete = r3.mapping_fraction.eq(1)
    if not (r3.loc[complete, widths + ["recovery_mae"]].eq(0).all().all()
            and recover.loc[recover.strategy.eq("R4_oracle"), "recovery_mae"].eq(0).all()):
        raise ValueError("Full-mapping reference is inconsistent")
    if not (r3.unresolved_cap.eq(r3.selected_parents-r3.revealed_pairs).all()
            and r3.groupby(TRIAL_KEYS).mapping_fraction.nunique().eq(len(cfg["mapping_levels"])).all()
            and not r3.duplicated(TRIAL_KEYS+["mapping_fraction"]).any()
            and r3.groupby(TRIAL_KEYS[:-1]+["mapping_fraction"]).repeat.nunique().eq(cfg["split_repeats"]).all()):
        raise ValueError("Incomplete or inconsistent E4 trial metadata")

    decisions = pd.read_csv(out/"E5_decision_impact.csv", usecols=TRIAL_KEYS+[
        "strategy", "mapping_fraction", "fraction", "marginal_certified_fraction",
        "shared_map_certified_fraction", "shared_map_false_certainties"])
    decisions = decisions.loc[decisions.strategy.eq("R3_disclosed")]
    if not (decisions.shared_map_false_certainties.eq(0).all()
            and decisions.shared_map_certified_fraction.ge(decisions.marginal_certified_fraction).all()
            and decisions.groupby(TRIAL_KEYS+["mapping_fraction"]).fraction.nunique().eq(len(cfg["low_fractions"])).all()
            and not decisions.duplicated(TRIAL_KEYS+["mapping_fraction","fraction"]).any()
            and len(decisions) == len(r3)*len(cfg["low_fractions"])):
        raise ValueError("Archived certification results are inconsistent")
    return r3, decisions


def replay(out, cache, cfg, archived, decisions):
    enroll = pd.read_csv(cache/"enrollments.csv")
    # One fixed presentation, 25% splits, repeat 1 for each tested window/cohort/mechanism.
    presentation = min(archived.presentation)
    cases = archived.loc[archived.presentation.eq(presentation)
                         & archived.rate.eq(.25) & archived.repeat.eq(1)]
    wanted = {tuple(getattr(row, k) for k in TRIAL_KEYS)
              for row in cases.loc[cases.mapping_fraction.eq(0)].itertuples()}
    truth = {}
    with (out/"E4_evaluator_only_truth.jsonl").open(encoding="utf-8") as archive:
        for line in archive:
            record = json.loads(line)
            key = tuple(record[k] for k in TRIAL_KEYS)
            if key in wanted:
                if key in truth:
                    raise ValueError("Duplicate evaluator trial")
                truth[key] = record
    if not wanted or set(truth) != wanted:
        raise ValueError("Missing evaluator-only replay records")

    stats_checked = 0
    for (window, cohort), part in cases.groupby(["window", "cohort"]):
        panel, events, _ = load_panel(cache, enroll.loc[enroll[COURSE_ID].eq(presentation)], window, cohort)
        oracle = original_count(events, panel.index)
        ctx = {"presentation": presentation, "window": window, "cohort": cohort}
        for mechanism, expected in part.groupby("mechanism"):
            sim = SplitSimulator(panel, events, mechanism, rng(cfg["seed"], ctx, mechanism, "allocation"))
            trial, recovery, hidden, parents = next(scenario_trials(
                sim, cfg | {"split_rates": [.25], "split_repeats": 1}, cfg["seed"],
                {**ctx, "mechanism": mechanism},
            ))
            key = tuple(trial[k] for k in TRIAL_KEYS)
            check = truth[key]
            if (trial["seed"] != check["seed"] or parents.tolist() != check["original_parent_ids"]
                    or hidden.tolist() != check["opaque_pair_ids"]):
                raise ValueError(f"Evaluator records differ on replay: {ctx} {mechanism}")
            decision_rows = decisions.loc[
                decisions.presentation.eq(presentation) & decisions.window.eq(window)
                & decisions.cohort.eq(cohort) & decisions.mechanism.eq(mechanism)
                & decisions.rate.eq(.25) & decisions.repeat.eq(1)]
            for archived_row in expected.itertuples():
                level = archived_row.mapping_fraction
                disclosed = revealed(len(hidden), level)
                if disclosed != archived_row.revealed_pairs:
                    raise ValueError("Disclosed alias count changed on replay")
                # This is the original simulation-provided cap, solely for replay of E4/E5.
                bounds = recovery.bounds(hidden[:disclosed], archived_row.unresolved_cap,
                                         fully_mapped=level == 1.)
                stats = error_metrics(oracle, bounds)
                for metric in stats.keys() & set(archived.columns):
                    np.testing.assert_allclose(stats[metric], getattr(archived_row, metric), atol=1e-12)
                np.testing.assert_allclose(stats["mae"], archived_row.recovery_mae, atol=1e-12)
                primary = window == cfg["main_window"] and cohort == "exposed"
                cert, _, _ = certify(recovery.obs, bounds, cfg["low_fractions"],
                                     cfg["joint_pairs"] if primary else 0)
                for fraction, marginal, refined in cert:
                    previous = decision_rows.loc[decision_rows.mapping_fraction.eq(level)
                                                 & decision_rows.fraction.eq(fraction)]
                    if len(previous) != 1:
                        raise ValueError("Expected one decision record per replayed scenario")
                    np.testing.assert_allclose(
                        [(marginal != 0).mean(), (refined != 0).mean()],
                        previous[["marginal_certified_fraction", "shared_map_certified_fraction"]]
                        .iloc[0].to_numpy(dtype=float),
                        atol=1e-12,
                    )
                stats_checked += 1
    return len(wanted), stats_checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/oulad"))
    args = parser.parse_args()
    record = json.loads((args.run/"run.json").read_text(encoding="utf-8"))
    if (record["protocol"], record["profile"], record["status"]) != ("advanced", "main", "complete"):
        parser.exit(2, "Expected the completed formal E1–E8 run.\n")
    current_inputs = json.loads((args.cache/"audit.json").read_text(encoding="utf-8"))
    if current_inputs["input_sha256"] != record["input_audit"]["input_sha256"]:
        parser.exit(2, "The source-data hashes differ from the archive.\n")
    for path in CODE:
        if hash_file(Path(__file__).with_name(path)) != record["source_sha256"][path]:
            parser.exit(2, f"Archived analysis source differs: {path}\n")
    cfg = record["config"]
    archived, decisions = archived_results(args.run, cfg)
    n_trials, n_levels = replay(args.run, args.cache, cfg, archived, decisions)
    print(f"Verified {len(archived):,} archived recovery scenarios and {len(decisions):,} cutoff records.")
    print(f"Replayed {n_trials} draws and {n_levels} disclosure conditions from the OULAD cache.")
    print("Archive coverage and certification checks passed.")


if __name__ == "__main__":
    main()
