from pathlib import Path
import hashlib
import json
import platform
import pandas as pd
import numpy as np
from scipy.stats import bootstrap

root=Path("outputs/jcal")
check=pd.read_csv(root/"E09/verified_100.csv")
assert len(check)==5100
print(check.groupby("source")[["learners","joint","marginal"]].sum())
pilot=pd.read_csv(root/"active_pilot.csv")
assert pilot.groupby(["presentation","draw","method"]).size().eq(6).all()
assert len(pilot)==22*3*3*6
pilot["extra"]=pilot.joint-pilot.marginal
summary=pilot.groupby(["module","budget","method"])[["joint","marginal","certified_in","extra"]].mean()
print(summary.groupby(["budget","method"]).mean().round(3))
summary.to_csv(root/"pilot_module.csv")
metrics=pd.read_parquet(root/"oulad_30/paired.parquet")
assert len(metrics)==118800
rows=[]
for mechanism,block in metrics.query("fraction==.2 and disclosure==.5").groupby("mechanism"):
    for metric,first,second in [("mae","Verified","Visible"),("wrong_in","Verified","Visible"),
                               ("cert_rate","Original","Marginal"),("in_rate","Original","Marginal")]:
        values=block.groupby(["module","method"])[metric].mean().unstack()
        diff=(values[first]-values[second]).to_numpy()
        assert len(diff)==7
        ci=bootstrap((diff,),np.mean,method="percentile",n_resamples=10000,
                     rng=np.random.default_rng(2026121509)).confidence_interval
        rows.append(dict(mechanism=mechanism,metric=metric,first=first,second=second,
                         first_mean=values[first].mean(),second_mean=values[second].mean(),
                         delta=diff.mean(),lower=ci.low,upper=ci.high))
pd.DataFrame(rows).to_csv(root/"paired_module_differences.csv",index=False)
print(pd.DataFrame(rows).round(6).to_string(index=False))
with (root/"manifest.json").open("w") as fp:
    files=[*Path("jcal").glob("*.py"),*Path("dapa").glob("*.py"),*Path("data/processed/oulad").glob("*"),*root.rglob("*.csv"),*root.rglob("*.parquet")]
    json.dump(dict(python=platform.python_version(),sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files if p.is_file()}),fp,indent=2)
