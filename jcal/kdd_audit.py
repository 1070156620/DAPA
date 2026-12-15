from pathlib import Path
import pandas as pd
import hashlib

root = Path("data/raw/kdd2015")
out = Path("outputs/jcal/KDD_audit")
out.mkdir(parents=True, exist_ok=True)
catalog = pd.read_csv(root/"object.csv")
dates = pd.read_csv(root/"date.csv").set_index("course_id")
valid = catalog.dropna(subset=["category"]).groupby(["course_id","module_id"]).category.nunique()
valid = valid[valid == 1].index
summary = []
for part in ["train","test"]:
    regs = pd.read_csv(root/part/f"enrollment_{part}.csv").set_index("enrollment_id")
    assert regs.index.is_unique and dates.index.is_unique
    start = pd.to_datetime(regs.course_id.map(dates["from"]))
    assert start.notna().all()
    seen, linked = set(), set()
    totals = dict(events=0, unknown_registration=0, matched=0, window_events=0, window_matched=0)
    for log in pd.read_csv(root/part/f"log_{part}.csv", chunksize=250000):
        eid = log.enrollment_id
        course = eid.map(regs.course_id)
        day = (pd.to_datetime(log.time.str[:10])-eid.map(start)).dt.days
        inside = day.between(0,27)
        good = pd.MultiIndex.from_arrays([course,log.object]).isin(valid)
        seen.update(eid[inside])
        linked.update(eid[inside & good])
        totals["events"] += len(log)
        totals["unknown_registration"] += int(course.isna().sum())
        totals["matched"] += int(good.sum())
        totals["window_events"] += int(inside.sum())
        totals["window_matched"] += int((inside & good).sum())
    summary.append(dict(part=part, registrations=len(regs), users=regs.username.nunique(),
        courses=regs.course_id.nunique(), zero_window=len(regs)-len(seen),
        only_unmatched=len(seen-linked), unmatched=totals["events"]-totals["matched"],
        window_unmatched=totals["window_events"]-totals["window_matched"],**totals))
    print(summary[-1],flush=True)
pd.DataFrame(summary).to_csv(out/"linkage.csv",index=False)
with (out/"sha256.txt").open("w") as fp:
    for p in sorted(root.rglob("*.csv")):
        with p.open("rb") as source:
            print(hashlib.file_digest(source,"sha256").hexdigest(),p.relative_to(root),file=fp)
