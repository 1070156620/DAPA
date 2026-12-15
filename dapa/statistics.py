"""Paired ranking summaries and external-criterion associations."""
import math
import numpy as np
from scipy import special, stats
from scipy.stats import rankdata

from .indicators import EPS


def pct(v):
    return (rankdata(v, method="average") - 1) / max(1, len(v) - 1)


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return np.dot(x, y) / denom if denom > EPS else np.nan


def group_set(scores, ids, fraction):
    scores = np.asarray(scores)
    size = min(len(scores), max(1, math.ceil(len(scores) * fraction)))
    ix = np.lexsort((ids, scores))
    result = np.zeros(len(scores), dtype=bool)
    result[ix[:size]] = True
    tie = size < len(scores) and scores[ix[size - 1]] == scores[ix[size]]
    return result, tie


def ranking_reference(scores, ids, fractions):
    result = {}
    for name, values in scores.items():
        values = np.asarray(values)
        q1, q3 = np.percentile(values, [25, 75])
        scale = q3 - q1
        if scale <= EPS:
            scale = values.std()
        ranked = pct(values)
        result[name] = (ranked, [group_set(values, ids, f) for f in fractions], scale)
    return result


def compare(before, after, ids, ranked, fractions):
    changed = not np.array_equal(before, after)
    ref, baseline_groups, scale = ranked
    if changed:
        now = pct(after)
        disp = np.abs(now - ref)
        delta = np.abs(after - before)
        mad, maxabs = delta.mean(), delta.max()
        avg, p90, p95, maximum = disp.mean(), *np.quantile(disp, [.9, .95]), disp.max()
        spearman = correlation(ref, now)
    else:
        disp = np.zeros(len(before))
        mad = maxabs = avg = p90 = p95 = maximum = 0.0
        spearman = 1.0 if scale > EPS else np.nan
    result = {"n": len(before), "mean_abs_score_change": mad, "max_abs_score_change": maxabs,
              "baseline_scale": scale, "scaled_score_change": mad / scale if scale > EPS else np.nan,
              "mean_rank_displacement": avg, "p90_rank_displacement": p90,
              "p95_rank_displacement": p95, "max_rank_displacement": maximum, "spearman": spearman}
    groups = []
    for frac, (mask, tie) in zip(fractions, baseline_groups, strict=True):
        new_mask, new_tie = group_set(after, ids, frac) if changed else (mask, tie)
        n = mask.sum()
        overlap = (mask & new_mask).sum()
        groups.append({"fraction": frac, "group_size": n, "baseline_boundary_tie": int(tie),
                       "perturbed_boundary_tie": int(new_tie),
                       "jaccard": overlap / (2 * n - overlap), "replacement_rate": 1 - overlap / n})
    return result, groups, disp


def interval(v, rng, n_boot):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n_units": 0, "mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    if len(v) == 1:
        return {"n_units": 1, "mean": v.mean(), "ci_lo": np.nan, "ci_hi": np.nan}
    if np.all(v == v[0]):
        return {"n_units": len(v), "mean": v[0], "ci_lo": v[0], "ci_hi": v[0]}
    # Bound the learner-resampling array size for large course cohorts.
    batch = max(1, min(n_boot, 250_000 // len(v)))
    resamples = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        end = min(start + batch, n_boot)
        resamples[start:end] = v[rng.integers(0, len(v), (end - start, len(v)))].mean(axis=1)
    lo, hi = np.quantile(resamples, [.025, .975])
    return {"n_units": len(v), "mean": v.mean(), "ci_lo": lo, "ci_hi": hi}


def criterion(panel, kind):
    if kind == "completion":
        include = np.ones(len(panel), dtype=bool)
        y = panel.final_result.ne("Withdrawn").to_numpy()
    else:
        include = panel.final_result.ne("Withdrawn").to_numpy()
        y = panel.final_result.isin(["Pass", "Distinction"]).to_numpy()
    return include, y[include].astype(float)


def score_association(panel, x, kind):
    include, y = criterion(panel, kind)
    if len(y) < 2:
        return np.nan
    return correlation(pct(np.asarray(x)[include]), y)


def logistic(panel, x, kind, adjusted):
    include, y = criterion(panel, kind)
    out = {"n": len(y), "events": int(y.sum()), "beta": np.nan, "se": np.nan,
           "odds_ratio": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "adjustment_used": False}
    if not 0 < y.sum() < len(y):
        return {**out, "status": "single_or_no_outcome"}
    x = np.asarray(x, dtype=float)[include]
    if x.std() <= EPS:
        return {**out, "status": "constant_score"}
    covariates = [np.ones(len(y)), (x - x.mean()) / x.std()]
    days = panel.eligible_days.to_numpy(dtype=float)[include]
    if adjusted and days.std() > EPS:
        covariates.append((days - days.mean()) / days.std())
    a = np.column_stack(covariates)
    out["adjustment_used"] = len(covariates) > 2
    if np.linalg.matrix_rank(a) != a.shape[1]:
        return {**out, "status": "collinear"}
    coeff = np.zeros(a.shape[1])
    for _ in range(70):
        eta = a @ coeff
        p = special.expit(eta)
        info = a.T @ (a * (p * (1-p))[:, None])
        if np.linalg.cond(info) > 1e12:
            return {**out, "status": "unstable_or_separated"}
        try:
            step = np.linalg.solve(info, a.T @ (y-p))
        except np.linalg.LinAlgError:
            return {**out, "status": "singular"}
        state_ll = np.sum(y*eta - np.logaddexp(0,eta))
        while np.max(np.abs(step)) > 1e-8:
            candidate = a @ (coeff + step)
            if np.sum(y*candidate - np.logaddexp(0,candidate)) >= state_ll - 1e-12:
                break
            step /= 2
        coeff += step
        if not np.isfinite(coeff).all() or np.max(np.abs(coeff)) > 30:
            return {**out, "status": "unstable_or_separated"}
        if np.max(np.abs(step)) < 1e-8:
            variance = np.linalg.solve(info, np.eye(info.shape[0]))[1, 1]
            if not 0 < variance < 1e4:
                return {**out, "status": "unstable_or_separated"}
            se, beta = np.sqrt(variance), coeff[1]
            return {**out, "status": "ok", "beta": beta, "se": se,
                    "odds_ratio": np.exp(beta), "ci_lo": np.exp(beta - 1.96 * se),
                    "ci_hi": np.exp(beta + 1.96 * se)}
    return {**out, "status": "nonconvergent"}


def random_effects(beta, se):
    beta = np.asarray(beta)
    se = np.asarray(se)
    mask = np.isfinite(beta) & np.isfinite(se) & (se > EPS)
    beta, se = beta[mask], se[mask]
    k = len(beta)
    out = {"presentations": k, "pooled_log_or": np.nan, "pooled_or": np.nan,
           "or_ci_lo": np.nan, "or_ci_hi": np.nan, "i_squared": np.nan, "tau_squared": np.nan,
           "fraction_positive": (beta > 0).mean() if k else np.nan}
    if k < 2:
        return out
    w = 1 / se**2
    fixed = np.average(beta, weights=w)
    q = np.sum(w * (beta-fixed)**2)
    tau = max(0, (q - k + 1) / (w.sum() - np.sum(w**2) / w.sum()))
    w = 1 / (se**2 + tau)
    mu, std = np.average(beta, weights=w), np.sqrt(1 / w.sum())
    return {**out, "pooled_log_or": mu, "pooled_or": np.exp(mu), "or_ci_lo": np.exp(mu-1.96*std),
            "or_ci_hi": np.exp(mu+1.96*std), "i_squared": max(0, (q-k+1)/q) if q > 0 else 0,
            "tau_squared": tau}


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    result = np.full(len(pvals), np.nan)
    valid = np.flatnonzero(np.isfinite(pvals))
    ix = valid[np.argsort(pvals[valid])]
    result[ix] = np.minimum(1, np.maximum.accumulate(pvals[ix] * np.arange(len(ix), 0, -1)))
    return result


def effect_size(groups):
    values = [x for x in groups if len(x)]
    n = sum(map(len, values))
    if len(values) < 2 or n <= len(values):
        return np.nan
    if all(np.all(x == values[0][0]) for x in values):
        return 0.0
    h = stats.kruskal(*values).statistic
    return max(0, (h - len(values) + 1)/(n - len(values)))
