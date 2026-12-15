"""Controlled representations and outcome-free behavior probes."""
import numpy as np
import pandas as pd

from .data import EVENT


def strict_representation(events, transform, rng):
    out = events.copy()
    if transform == "T1":
        codes = np.sort(events.site.unique())
        remap = dict(zip(codes, rng.permutation(len(codes)), strict=True))
        out["site"] = out.site.map(remap).astype("int64")
    elif transform == "T2":
        right = out.loc[out.clicks >= 2].copy()
        right["clicks"] //= 2
        out.loc[right.index, "clicks"] -= right.clicks
        out = pd.concat([out, right], ignore_index=True)
    elif transform == "T3":
        types = sorted(events.type.dropna().unique())
        names = rng.permutation([f"category_{i}" for i in range(len(types))])
        out["type"] = out.type.map(dict(zip(types, names, strict=True)))
    elif transform == "T4":
        out = out.iloc[rng.permutation(len(out))]
    else:
        raise ValueError(transform)
    return out


def split_representation(events, selected):
    """Split selected resources into two represented IDs with shared original IDs."""
    out = events.copy()
    out["site"] = out.original * 2
    mask = out.original.isin(selected)
    extra = out.loc[mask & out.clicks.ge(2)].copy()
    extra["clicks"] //= 2
    out.loc[extra.index, "clicks"] -= extra.clicks
    out.loc[mask, "site"] += 1
    return pd.concat([out, extra], ignore_index=True)


def check_conservation(before, after):
    keys = ["user", "day", "original"]
    left = before.groupby(keys, sort=True).clicks.sum()
    right = after.groupby(keys, sort=True).clicks.sum()
    if not left.equals(right):
        raise ValueError("Clicks changed for a learner, date, or canonical resource")
    if not after.clicks.gt(0).all() or after.groupby("site").original.nunique().gt(1).any():
        raise ValueError("Resource mapping is ambiguous or contains non-positive click rows")


def split_increments(panel, events):
    # Besides T5's two child labels, only represented-resource counts can change.
    # A learner touches both labels iff at least one of their canonical daily rows can be split.
    positive_splits = events.loc[events.clicks.ge(2), ["user", "original"]].drop_duplicates()
    return positive_splits.assign(row=panel.index.get_indexer(positive_splits.user))


def behavior(panel, events, transform, rng=None, catalog=None):
    """Apply one defined change per eligible learner with an observed positive event."""
    visits = events.sort_values(["user", "day", "site"], kind="stable")
    anchors = visits if rng is None else visits.iloc[rng.permutation(len(visits))]
    first = anchors.drop_duplicates("user").set_index("user")
    if transform == "B1":
        added = first.reset_index()[EVENT].copy()
        added["clicks"] = 1
        eligible = added.user.to_numpy()
        return pd.concat([events, added], ignore_index=True), eligible
    if transform == "B5":
        week_counts = visits.assign(week=visits.day // 7).groupby("user").week.nunique()
        eligible = week_counts.index[week_counts.ge(2)].to_numpy()
        out = events.copy()
        selected = out.user.isin(eligible)
        out.loc[selected, "day"] = out.loc[selected, "user"].map(first.day).to_numpy()
        return out, eligible

    visited_days = visits.groupby("user", sort=False).day.agg(set) if transform == "B2" else None
    visited_resources = visits.groupby("user", sort=False).original.agg(set) if transform == "B3" else None
    visited_types = (visits.dropna(subset=["type"]).groupby("user", sort=False).type.agg(set)
                     if transform == "B4" else None)
    visible = visits if catalog is None else catalog
    typed = visible.dropna(subset=["type"]).drop_duplicates("original").sort_values("original")
    def choose(candidates):
        if rng is None:
            return next(iter(candidates), None)
        choices = list(candidates)
        return choices[rng.integers(len(choices))] if choices else None
    site_by_type = {kind: tuple(group.original) for kind, group in typed.groupby("type", sort=True)}
    types = tuple(site_by_type)
    added = []
    for user, row in first.iterrows():
        day, site, kind = row.day, row.original, row.type
        if transform == "B2":
            start, stop = panel.loc[user, ["start", "stop"]]
            day = choose(t for t in range(int(start), int(stop)) if t not in visited_days[user])
            if day is None:
                continue
        elif transform == "B3":
            site = choose(s for s in site_by_type.get(kind, ()) if s not in visited_resources[user])
            if site is None:
                continue
        elif transform == "B4":
            prior = visited_types.get(user, set())
            kind = choose(t for t in types if t not in prior)
            if kind is None:
                continue
            site = site_by_type[kind][0]
        else:
            raise ValueError(transform)
        added.append((user, day, site, site, kind, 1))
    if not added:
        return events, np.array([], dtype="int64")
    additions = pd.DataFrame(added, columns=EVENT)
    return pd.concat([events, additions], ignore_index=True), additions.user.to_numpy()
