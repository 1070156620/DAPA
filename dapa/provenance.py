"""Blind resource observations, nested disclosures, and exact conditional bounds."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .statistics import group_set


@dataclass
class Observation:
    """The analyst can see only the learner/display incidence and display types."""
    visits: csr_matrix
    types: np.ndarray


def incidence(user, site, shape):
    a = csr_matrix((np.ones(len(user), dtype=np.int32), (user, site)), shape=shape)
    a.data[:] = 1
    return a


class SplitSimulator:
    """Internal simulator. Never pass this object or its latent IDs to recovery."""
    def __init__(self, panel, events, mechanism, rng):
        self.n = len(panel)
        canon, site = np.unique(events.original, return_inverse=True)
        self.resources = canon
        user = panel.index.get_indexer(events.user)
        click = events.clicks.to_numpy(dtype=np.int64)
        assert np.all(user >= 0) and np.all(click > 0)
        # Allow a parent with one positive record in some learners; selection is uniform
        # over parents with at least one daily record that could produce two children.
        self.eligible = np.unique(site[click >= 2])
        self.types = (events.assign(index=site).drop_duplicates("index").set_index("index")["type"]
                      .reindex(np.arange(len(canon))).fillna("").to_numpy())
        if mechanism == "balanced":
            left = click // 2
        elif mechanism == "stochastic":
            propensity = rng.beta(2, 2, size=self.n)
            left = rng.binomial(click, propensity[user])
        elif mechanism == "day_routing":
            # An entire recorded row stays on one child. This mechanism is leave-out only.
            days = events.day.to_numpy()
            route = rng.integers(0, 2, size=int(days.max()) + 1) if len(days) else np.empty(0, int)
            left = click * route[days]
        else:
            raise ValueError(f"Unknown split mechanism {mechanism}")
        right = click - left
        if not (np.array_equal(left + right, click) and (left >= 0).all() and (right >= 0).all()):
            raise AssertionError("Click conservation failed for the same learner, day and parent")
        shape = self.n, len(canon)
        self.base = incidence(user, site, shape).tocoo()
        self.left = incidence(user[left > 0], site[left > 0], shape).tocoo()
        self.right = incidence(user[right > 0], site[right > 0], shape).tocoo()

    def project(self, selected, rng):
        """Materialize anonymous display incidence and retain a separate evaluator key."""
        q = len(self.resources)
        flag = np.zeros(q, dtype=bool)
        flag[selected] = True
        # Only IDs in the displayed catalog are assigned an opaque label.
        alias_second = np.full(q, -1, dtype=int)
        alias_second[selected] = q + np.arange(len(selected))
        opaque = rng.permutation(q + len(selected))
        a = ~flag[self.base.col]
        b = flag[self.left.col]
        c = flag[self.right.col]
        rows = np.r_[self.base.row[a], self.left.row[b], self.right.row[c]]
        cols = np.r_[self.base.col[a], self.left.col[b], alias_second[self.right.col[c]]]
        obs = incidence(rows, opaque[cols], (self.n, len(opaque)))
        visible_types = np.empty(len(opaque), dtype=object)
        visible_types[opaque] = np.r_[self.types, self.types[selected]]
        # This truth object is held by the evaluator and used for disclosures only.
        pairs = np.column_stack((opaque[selected], opaque[alias_second[selected]]))
        return Observation(obs, visible_types), pairs


@dataclass
class Bounds:
    estimate: np.ndarray
    wide_low: np.ndarray
    binary_low: np.ndarray
    budget_low: np.ndarray
    unknown_by_type: np.ndarray
    unknown_columns: np.ndarray
    type_code: np.ndarray
    budget: int


class Recovery:
    def __init__(self, obs):
        self.obs = obs
        self.raw = obs.visits.getnnz(axis=1)
        # Unknown types are wildcard-compatible. When present, use the untyped
        # graph for the whole observation to keep every feasible pair available.
        types = obs.types if np.all(obs.types != "") else np.full(len(obs.types), "")
        _, self.type_code = np.unique(types, return_inverse=True)
        d = len(self.type_code)
        k = int(self.type_code.max()) + 1 if d else 0
        conversion = csr_matrix((np.ones(d, dtype=np.int32), (np.arange(d), self.type_code)),
                                shape=(d,k))
        self.observed_by_type = (obs.visits @ conversion).toarray()
        known_type = np.flatnonzero(obs.types != "")
        self.type_breadth = self._breadth(known_type)

    def _breadth(self, known):
        if not len(known):
            return np.zeros(len(self.raw), dtype=int)
        _, code = np.unique(self.obs.types[known], return_inverse=True)
        g = csr_matrix((np.ones(len(known), np.int32),(known,code)),
                       shape=(len(self.obs.types),int(code.max())+1))
        return (self.obs.visits @ g).getnnz(axis=1)

    def bounds(self, disclosed_pairs, budget, fully_mapped=False):
        """Take only independently verified complete disjoint pairs and an optional cap."""
        d = np.asarray(disclosed_pairs, dtype=int).reshape(-1,2)
        n = len(self.obs.types)
        if len(d) and (d.min() < 0 or d.max() >= n or len(np.unique(d)) != 2 * len(d)):
            raise ValueError("Disclosed alias links must be disjoint display pairs")
        est = self.raw.copy()
        if len(d):
            a, b = self.obs.visits[:, d[:,0]], self.obs.visits[:, d[:,1]]
            est -= np.asarray(a.multiply(b).sum(axis=1)).ravel()
        columns = np.ones(n, dtype=bool)
        columns[d.ravel()] = False
        unknown = self.observed_by_type.copy()
        for category in np.unique(self.type_code[d.ravel()]):
            bits = d.ravel()
            cols = bits[self.type_code[bits] == category]
            unknown[:,category] -= self.obs.visits[:,cols].getnnz(axis=1)
        if fully_mapped:
            # Remaining display IDs are verified singletons under M0.
            unknown[:] = 0
            columns[:] = False
        total = unknown.sum(axis=1)
        pair_capacity = (unknown // 2).sum(axis=1)
        return Bounds(est, est - total + (total > 0), est - pair_capacity,
                      est - np.minimum(budget,pair_capacity), unknown, columns,
                      self.type_code, int(budget))


def pair_bounds(obs, result, i, j):
    """Exact C_j − C_i limits for complete same-type graphs and an upper budget."""
    ai = obs.visits.indices[obs.visits.indptr[i]:obs.visits.indptr[i+1]]
    aj = obs.visits.indices[obs.visits.indptr[j]:obs.visits.indptr[j+1]]
    common = np.intersect1d(ai, aj, assume_unique=True)
    common = common[result.unknown_columns[common]]
    c = np.bincount(result.type_code[common], minlength=result.unknown_by_type.shape[1])
    si, sj = result.unknown_by_type[i], result.unknown_by_type[j]
    max_i = min(result.budget, int(np.minimum(si//2, si-c).sum()))
    max_j = min(result.budget, int(np.minimum(sj//2, sj-c).sum()))
    difference = int(result.estimate[j] - result.estimate[i])
    return difference - max_j, difference + max_i


def rank_bounds(lower, upper):
    """Tie priority is ascending row order (the panel is sorted by learner ID)."""
    n = len(lower)
    low_keys = np.asarray(lower,dtype=np.int64) * n + np.arange(n)
    high_keys = np.asarray(upper,dtype=np.int64) * n + np.arange(n)
    first = 1 + np.searchsorted(np.sort(high_keys), low_keys, side="left")
    last = np.searchsorted(np.sort(low_keys), high_keys, side="right")
    return first, last


def certify(obs, result, fractions, pair_budget):
    """Refine marginal certificates by selected exact shared-map comparisons."""
    low, high = result.budget_low, result.estimate
    first, last = rank_bounds(low,high)
    refined_first, refined_last = first.copy(), last.copy()
    n = len(low)
    k_values = [max(1,int(np.ceil(f*n))) for f in fractions]
    examined = set()
    decisive = 0
    max_per_cutoff = max(0,pair_budget//len(k_values))
    for k in k_values:
        borderline = np.flatnonzero((first <= k) & (last > k))
        order = np.lexsort((borderline,np.abs((first[borderline]+last[borderline])/2 - k)))
        # Prioritize pairs near the cutoff without labels or oracle ranks.
        count = 0
        if not max_per_cutoff:
            continue
        chosen = borderline[order[:2*max_per_cutoff+2]]
        for a,b in combinations(chosen,2):
            i,j=sorted((int(a),int(b)))
            if (i,j) in examined or high[i] <= low[j] or high[j] < low[i]:
                continue
            examined.add((i,j))
            count+=1
            l,u=pair_bounds(obs,result,i,j)
            if l >= 0:  # i precedes j, including ties
                refined_first[j]+=1
                refined_last[i]-=1
                decisive+=1
            elif u < 0:
                refined_first[i]+=1
                refined_last[j]-=1
                decisive+=1
            if count >= max_per_cutoff:
                break
    rows=[]
    for frac,k in zip(fractions,k_values,strict=True):
        basic = np.where(last<=k,1,np.where(first>k,-1,0))
        better=np.where(refined_last <= k,1,np.where(refined_first > k,-1,0))
        rows.append((frac,basic,better))
    return rows,len(examined),decisive


def error_metrics(oracle, bounds):
    delta=np.abs(bounds.estimate-oracle)
    out={"mae":delta.mean(),"max_error":delta.max(),"exact_rate":np.mean(delta==0)}
    for name,l in (("unrestricted",bounds.wide_low),("typed_binary",bounds.binary_low),
                   ("typed_budget",bounds.budget_low)):
        width=bounds.estimate-l
        covered=(l<=oracle) & (oracle<=bounds.estimate)
        if not covered.all():
            raise AssertionError(f"{name} bounds excluded the oracle")
        out.update({f"{name}_coverage":covered.mean(),f"{name}_mean_width":width.mean(),
                    f"{name}_exact_fraction":np.mean(width==0)})
    return out
