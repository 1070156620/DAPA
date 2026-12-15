"""Regression tests for the invariants and the runnable experiment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from dapa.__main__ import config
from dapa.data import EVENT, prepare
from dapa.experiment import run
from dapa.indicators import base_indicators
from dapa.transforms import (behavior, check_conservation, split_increments, split_representation,
                              strict_representation)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame({"start":[0,0,0], "stop":[20,20,20],
                                   "eligible_days":[20,20,20]}, index=pd.Index([1,2,3],name="user"))
        self.events = pd.DataFrame([(1,0,9,9,"forum",4), (1,8,9,9,"forum",1),
                                    (2,1,10,10,"quiz",1), (2,3,11,11,"quiz",2), (2,4,12,12,"forum",3)], columns=EVENT)

    def test_equivalent_representations_and_zero_activity(self):
        pre = base_indicators(self.panel,self.events)
        self.assertEqual(pre.loc[3,"total_clicks"],0)
        self.assertEqual(pre.loc[3,"active_days"],0)
        for name in ("T1","T2","T3","T4"):
            after = strict_representation(self.events,name,np.random.default_rng(2))
            check_conservation(self.events,after)
            pd.testing.assert_frame_equal(pre,base_indicators(self.panel,after))

    def test_materialized_split_and_zero_fragments(self):
        altered = split_representation(self.events,[9,10])
        check_conservation(self.events,altered)
        self.assertTrue(altered.clicks.gt(0).all())
        before, after = [base_indicators(self.panel,v) for v in (self.events,altered)]
        expected = before.copy()
        increments = split_increments(self.panel,self.events)
        rows = increments.loc[increments.original.isin([9,10]),"row"].to_numpy()
        expected["unique_resources"] += np.bincount(rows,minlength=len(expected))
        pd.testing.assert_frame_equal(after,expected)
        self.assertEqual(after.loc[2,"unique_resources"],before.loc[2,"unique_resources"])

    def test_behavior_probes_respect_exposure(self):
        before = base_indicators(self.panel,self.events)
        expected = [("B1","total_clicks",1),("B2","active_days",1),
                    ("B3","unique_resources",1),("B4","activity_types",1),
                    ("B5","active_days",-1)]
        for transform,score,direction in expected:
            altered, ids = behavior(self.panel,self.events,transform)
            self.assertGreater(len(ids),0)
            self.assertTrue((altered.day < 20).all())
            after = base_indicators(self.panel,altered)
            self.assertTrue(((after.loc[ids,score] - before.loc[ids,score]) * direction > 0).all())
            if transform == "B5":
                pd.testing.assert_series_equal(after.total_clicks,before.total_clicks)
                pd.testing.assert_series_equal(after.canonical_resources,before.canonical_resources)

    def test_e1_to_e7_small_pipeline(self):
        cfg = config(Path("configs/experiment.json"),"main")
        cfg.update(fixed_days=[28, 56], split_rates=[.5], split_repeats=2, bootstrap_repeats=6, e7_holdout_modules=1)
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            raw=Path(directory)/"raw"
            raw.mkdir()
            info, enroll, resources, courses, events = [], [], [], [], []
            for course_index, name in enumerate(("AAA","BBB","CCC")):
                prefix=(name,"2014J")
                courses.append((*prefix,100))
                for site, kind in enumerate(("forum","forum","quiz","resource"),1):
                    resources.append((site,*prefix,kind,"?","?"))
                for ix in range(8):
                    user=100*course_index+ix
                    if ix == 0:
                        user=500  # shared learner removed from E7 development
                    info.append((*prefix,user,("Withdrawn","Fail","Pass","Distinction")[ix%4]))
                    enroll.append((*prefix,user, "?" if ix == 6 else -2, 19 if ix%4==0 else "?"))
                    if ix == 7:
                        continue  # zero clicks with positive exposure
                    for site, day in ((1,1+ix),(2,10+ix),(3,18+ix)):
                        events.append((*prefix,user,site,day,1+ix))
            files = {
                "studentInfo.csv":(info,["code_module","code_presentation","id_student","final_result"]),
                "studentRegistration.csv":(enroll,["code_module","code_presentation","id_student","date_registration","date_unregistration"]),
                "vle.csv":(resources,["id_site","code_module","code_presentation","activity_type","week_from","week_to"]),
                "courses.csv":(courses,["code_module","code_presentation","module_presentation_length"]),
                "studentVle.csv":(events,["code_module","code_presentation","id_student","id_site","date","sum_click"]),
            }
            for name,(rows,columns) in files.items():
                pd.DataFrame(rows,columns=columns).to_csv(raw/name,index=False)
            cache,out=Path(directory)/"cache",Path(directory)/"out"
            prepare(raw,cache,cfg)
            run(cache,out,cfg,"test")
            for prefix in ("E1_","E2_","E3_","E4_","E5_","E6_","E7_"):
                self.assertTrue(list(out.glob(prefix+"*")),prefix)
            maps=json.loads((out/"E7_protocol.json").read_text(encoding="utf-8"))
            self.assertFalse(set(maps["development_modules"]) & set(maps["heldout_modules"]))
            self.assertNotEqual(maps["development_perturbation_seed"],maps["test_perturbation_seed"])
            flow=pd.read_csv(out/"E1_sample_flow.csv")
            self.assertTrue((flow.unknown_exposure==1).all())
            self.assertTrue((flow.zero_activity_scored>=1).all())
            self.assertTrue({"25%len","40%len"} <= set(flow.window))
            checks=pd.read_csv(out/"E2_representation.csv")
            self.assertTrue(checks.loc[checks["transform"].isin(["T1","T2","T3","T4"]),
                                       "max_abs_score_change"].eq(0).all())


if __name__ == "__main__":
    unittest.main()
