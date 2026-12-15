"""Indicators, scoring references, and their preregistered response matrix."""
import numpy as np
import pandas as pd

# A score's parent determines the behavior hypothesis when the transform is monotone.
SCORES = {
    "total_clicks": ("B1_raw", "total_clicks", "raw"),
    "active_days": ("B1_raw", "active_days", "raw"),
    "unique_resources": ("B1_raw", "unique_resources", "raw"),
    "activity_types": ("B1_raw", "activity_types", "raw"),
    "clicks_per_active_day": ("B1_raw", "clicks_per_active_day", "raw"),
    "weekly_regularity": ("B1_raw", "weekly_regularity", "raw"),
    "clicks_per_eligible_day": ("B2_exposure", "clicks_per_eligible_day", "raw"),
    "active_day_rate": ("B2_exposure", "active_day_rate", "raw"),
    "course_z_clicks": ("B3_course", "total_clicks", "course_z"),
    "course_z_resources": ("B3_course", "unique_resources", "course_z"),
    "course_pct_clicks": ("B3_course", "total_clicks", "course_pct"),
    "course_pct_resources": ("B3_course", "unique_resources", "course_pct"),
    "canonical_resources": ("B4_canonical", "canonical_resources", "raw"),
    "canonical_types": ("B4_canonical", "canonical_types", "raw"),
    "log_clicks": ("B5_robust", "total_clicks", "log"),
    "log_resources": ("B5_robust", "unique_resources", "log"),
    "winsor_clicks": ("B5_robust", "total_clicks", "winsor"),
    "winsor_resources": ("B5_robust", "unique_resources", "winsor"),
    "reference_z_clicks": ("B5_robust", "total_clicks", "reference_z"),
    "reference_z_resources": ("B5_robust", "unique_resources", "reference_z"),
    "constant": ("negative_control", "constant", "raw"),
}
# Positive, zero, negative, or None when there is no uniform expected response.
EXPECT = {
    "total_clicks": (1, 1, 1, 1, 0),
    "active_days": (0, 1, 0, 0, -1),
    "unique_resources": (0, 0, 1, 1, 0),
    "activity_types": (0, 0, 0, 1, 0),
    "clicks_per_active_day": (1, None, 1, 1, 1),
    "weekly_regularity": (None, None, None, None, -1),
    "clicks_per_eligible_day": (1, 1, 1, 1, 0),
    "active_day_rate": (0, 1, 0, 0, -1),
    "canonical_resources": (0, 0, 1, 1, 0),
    "canonical_types": (0, 0, 0, 1, 0),
    # Positive criterion for the flat-score falsification control.
    "constant": (1, 1, 1, 1, None),
}
EPS = 1e-10


def base_indicators(panel, events):
    out = pd.DataFrame(0.0, index=panel.index, columns=list(EXPECT))
    if out.empty:
        return out
    g = events.groupby("user", sort=False)
    out["total_clicks"] = g.clicks.sum().reindex(out.index, fill_value=0)
    for target, name in (("active_days", "day"), ("unique_resources", "site"),
                         ("activity_types", "type"), ("canonical_resources", "original"),
                         ("canonical_types", "type")):
        out[target] = g[name].nunique().reindex(out.index, fill_value=0)
    out["clicks_per_active_day"] = out.total_clicks / out.active_days.clip(lower=1)
    out["clicks_per_eligible_day"] = out.total_clicks / panel.eligible_days
    out["active_day_rate"] = out.active_days / panel.eligible_days
    n_weeks = (int(panel.stop.max()) + 6) // 7
    weeks = np.arange(n_weeks) * 7
    starts = panel.start.to_numpy()[:, None]
    stops = panel.stop.to_numpy()[:, None]
    exposed = np.maximum(0, np.minimum(stops, weeks + 7) - np.maximum(starts, weeks))
    weekly = np.zeros(exposed.shape)
    if not events.empty:
        np.add.at(weekly, (out.index.get_indexer(events.user), events.day.to_numpy() // 7),
                  events.clicks.to_numpy())
    rates = np.divide(weekly, exposed, out=np.zeros_like(weekly), where=exposed > 0)
    num = (exposed > 0).sum(axis=1)
    avg = rates.sum(axis=1) / num
    variance = np.maximum(0, (rates ** 2).sum(axis=1) / num - avg ** 2)
    out["weekly_regularity"] = np.divide(avg, avg + np.sqrt(variance),
                                         out=np.zeros_like(avg), where=avg > 0)
    return out


def fit_reference(base):
    cols = ("total_clicks", "unique_resources")
    return {
        col: (base[col].mean(), base[col].std(ddof=0), np.sort(base[col].to_numpy()))
        for col in cols
    }


def score(base, course_ref, pooled_ref):
    out = {}
    for name, (_, col, kind) in SCORES.items():
        v = base[col].to_numpy(dtype=float)
        if kind == "raw":
            out[name] = v
        elif kind == "log":
            out[name] = np.log1p(v)
        else:
            mu, sd, ordered = (pooled_ref if kind == "reference_z" else course_ref)[col]
            if kind.endswith("_z"):
                out[name] = (v - mu) / sd if sd > EPS else np.zeros(len(v))
            elif kind == "winsor":
                lo, hi = np.quantile(ordered, [.01, .99])
                out[name] = np.clip(v, lo, hi)
            else:
                lo = np.searchsorted(ordered, v, side="left")
                hi = np.searchsorted(ordered, v, side="right")
                out[name] = (lo + hi) / (2 * len(ordered))
    return pd.DataFrame(out, index=base.index)
