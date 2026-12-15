"""Tests for the disclosure boundary and its analytical guarantees."""
from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from dapa.provenance import (Observation, Recovery, SplitSimulator, certify,
                             error_metrics, incidence, pair_bounds)
from dapa.selection import choose, folds, revealed


class AdvancedTests(unittest.TestCase):
    def test_exact_bounds_against_all_matchings(self):
        types=np.array(["a","a","a","b","b"])
        masks=np.arange(1 << len(types))
        students,columns=np.nonzero((masks[:,None] & (1 << np.arange(len(types))))!=0)
        obs=Observation(incidence(students,columns,(len(masks),len(types))),types)
        analyzer=Recovery(obs)
        edges=[(a,b) for a,b in combinations(range(len(types)),2) if types[a]==types[b]]
        matchings=[list(m) for k in range(3) for m in combinations(edges,k)
                   if len({x for pair in m for x in pair})==2*k]
        for budget in range(3):
            r=analyzer.bounds([],budget)
            scores=np.array([analyzer.bounds(m,0,fully_mapped=True).estimate
                             for m in matchings if len(m)<=budget])
            np.testing.assert_array_equal(scores.min(axis=0),r.budget_low)
            np.testing.assert_array_equal(scores.max(axis=0),r.estimate)
            for i,j in combinations(range(len(masks)),2):
                pair=scores[:,j]-scores[:,i]
                self.assertEqual(pair_bounds(obs,r,i,j),(pair.min(),pair.max()))

    def test_shared_map_resolves_cutoff_pair(self):
        obs=Observation(incidence([0,0,0,1,1],[0,1,2,0,1],(2,3)),np.array(["a","a","b"]))
        r=Recovery(obs).bounds([],1)
        self.assertEqual(pair_bounds(obs,r,0,1),(-1,-1))
        cases,tested,confirmed=certify(obs,r,[.5],6)
        self.assertEqual((tested,confirmed),(1,1))
        _,marginal,joint=cases[0]
        np.testing.assert_array_equal(marginal,[0,0])
        np.testing.assert_array_equal(joint,[-1,1])

    def test_opaque_observation_and_exact_full_mapping(self):
        panel=pd.DataFrame(index=pd.Index([45,90,120],name="user"))
        logs=pd.DataFrame({"user":[45,45,45,90,90,90],"original":[101,101,708,101,101,450],
                           "day":[0,2,1,1,8,2],"clicks":[1,3,2,3,1,2],"type":["a"]*6})
        for mechanism in ("balanced","stochastic","day_routing"):
            sim=SplitSimulator(panel,logs,mechanism,np.random.default_rng(8))
            obs,truth=sim.project(sim.eligible,np.random.default_rng(11))
            self.assertEqual(set(vars(obs)),{"visits","types"})
            self.assertTrue(np.max(truth)<100)
            oracle=np.array([2,2,0])
            analysis=Recovery(obs)
            full=analysis.bounds(truth,0,fully_mapped=True)
            np.testing.assert_array_equal(full.estimate,oracle)
            self.assertEqual(error_metrics(oracle,full)["typed_budget_mean_width"],0)
            previous=np.inf
            for level in (0,.25,.50,.75,1):
                known=revealed(len(truth),level)
                r=analysis.bounds(truth[:known],len(truth)-known,fully_mapped=level==1)
                stat=error_metrics(oracle,r)
                self.assertEqual(stat["typed_budget_coverage"],1)
                self.assertLessEqual(stat["mae"],previous)
                previous=stat["mae"]

    def test_all_folds_and_development_exclusion(self):
        data={p:SimpleNamespace(panel=pd.DataFrame(index=ids))
              for p,ids in {"AAA_1":[1,2],"AAA_2":[2,3],"BBB_1":[1,4],"CCC_1":[5,6]}.items()}
        schedules=list(folds(data,["module","presentation"]))
        self.assertEqual(len(schedules),7)
        for kind, label,train,test,excluded in schedules:
            self.assertFalse(set(train)&set(test))
            if kind=="module":
                self.assertTrue(all(not p.startswith(label+"_") for p in train))
            if label=="AAA":
                self.assertEqual(excluded,{1,2,3})
                self.assertEqual(test,["AAA_1","AAA_2"])

    def test_pareto_selection_and_ablation(self):
        def metric(score,r,j,rho,passes=True):
            return {"score":score,"rank_shift":r,"jaccard":j,"rho":rho,"strict":True,
                    "response_pass":passes,"response":1 if passes else 0,"unexpected":0}
        pool=[metric("static",0,1,.10,False),metric("mapped_resources",.01,.98,.2),
              metric("active_days",.01,.97,.21),metric("dominated",.2,.5,.1)]
        s,front=choose(pool,"S4_DAPA")
        self.assertEqual(s,"mapped_resources")
        self.assertEqual(front,{"mapped_resources","active_days"})
        self.assertEqual(choose(pool,"A_drop_response")[0],"static")
        self.assertEqual(choose(pool,"A_drop_mapping")[0],"active_days")
        self.assertEqual(choose(pool,"S1_association")[0],"active_days")


if __name__ == "__main__":
    unittest.main()
