"""Check construct-constrained estimators and universal rank certificates."""
from itertools import combinations
import unittest

import numpy as np

from dapa.construct_selection import candidate_scores
from dapa.provenance import Observation, Recovery, certify, incidence
from dapa.statistics import group_set, pct


class SupplementTests(unittest.TestCase):
    def test_candidate_scores_use_only_public_information(self):
        obs = Observation(incidence([0,0,0,0,1,1], [0,1,2,3,0,3], (2,4)),
                          np.array(["a","a","b","b"]))
        recovery = Recovery(obs)
        empty, bounds = candidate_scores(recovery, np.empty((0,2), dtype=int), False)
        np.testing.assert_array_equal(empty["display_count"][1], [4,2])
        np.testing.assert_array_equal(empty["typed_interval_midpoint"][1], [3,2])
        np.testing.assert_array_equal(bounds.binary_low, bounds.budget_low)
        np.testing.assert_array_equal(pct(empty["z_display_count"][0]),
                                      pct(empty["display_count"][0]))
        np.testing.assert_array_equal(empty["z_display_count"][1], empty["display_count"][1])
        full, bounds = candidate_scores(recovery, np.array([[0,1], [2,3]]), True)
        np.testing.assert_array_equal(full["mapped_resources"][1], [2,2])
        np.testing.assert_array_equal(full["typed_interval_midpoint"][1], bounds.estimate)
        np.testing.assert_array_equal(bounds.binary_low, bounds.estimate)

    def test_public_pair_certificates_hold_for_every_small_mapping(self):
        masks = np.arange(1 << 6)
        students, ids = np.nonzero((masks[:,None] & (1 << np.arange(6))) != 0)
        obs = Observation(incidence(students, ids, (len(masks),6)), np.array(["a"]*6))
        analy = Recovery(obs)
        known = [(0,1)]
        for cap in (0,1,2):
            bounds = analy.bounds(known, cap)
            cases, _, _ = certify(obs, bounds, [.1,.2,.3], 36)
            edges = list(combinations(range(2,6),2))
            states = [pairs for k in range(cap+1) for pairs in combinations(edges,k)
                      if len(set(x for pair in pairs for x in pair)) == 2*k]
            scores = np.array([analy.bounds(known+list(pairs),0,True).estimate for pairs in states])
            np.testing.assert_array_equal(scores.min(axis=0), bounds.budget_low)
            np.testing.assert_array_equal(scores.max(axis=0), bounds.estimate)
            for values in scores:
                for fraction, marginal, refined in cases:
                    truth, _ = group_set(values, masks, fraction)
                    for cert in (marginal,refined):
                        np.testing.assert_array_equal((cert == 1)[cert != 0], truth[cert != 0])


if __name__ == "__main__":
    unittest.main()
