"""Read the five OULAD tables and cache positive, registered-period activity."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd

COURSE = ["code_module", "code_presentation"]
LEARNER = [*COURSE, "id_student"]
COURSE_ID = "presentation"
OUTCOMES = {"Withdrawn", "Fail", "Pass", "Distinction"}
SCHEMA = {
    "studentInfo.csv": [*LEARNER, "final_result"],
    "studentRegistration.csv": [*LEARNER, "date_registration", "date_unregistration"],
    "vle.csv": [*COURSE, "id_site", "activity_type", "week_from", "week_to"],
    "courses.csv": [*COURSE, "module_presentation_length"],
    "studentVle.csv": [*LEARNER, "id_site", "date", "sum_click"],
}
URL = "https://archive.ics.uci.edu/static/public/349/open%2Buniversity%2Blearning%2Banalytics%2Bdataset.zip"
EVENT = ["user", "day", "site", "original", "type", "clicks"]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hash_file(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(raw, archive=None):
    """Extract the five named CSVs using exact member basenames."""
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / name).is_file() for name in SCHEMA):
        print(f"Five CSV files already present: {raw}", flush=True)
        return
    if archive is None:
        archive = raw / "oulad.zip"
        if not archive.is_file():
            partial = raw / "oulad.zip.part"
            with urlopen(URL, timeout=120) as response, partial.open("wb") as f:
                copyfileobj(response, f)
            with zipfile.ZipFile(partial) as z:
                if not z.namelist():
                    raise ValueError("OULAD archive is empty")
            partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        for name in SCHEMA:
            matches = [i for i in z.infolist() if Path(i.filename).name == name and not i.is_dir()]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} in {archive}, found {len(matches)}")
            target = raw / name
            if not target.exists():
                partial = raw / f"{name}.part"
                with z.open(matches[0]) as source, partial.open("wb") as f:
                    copyfileobj(source, f)
                partial.replace(target)
    write_json(raw / "download.json", {"source": URL, "archive_sha256": hash_file(archive)})


def key_checks(df, keys, name):
    missing = int(df[keys].isna().any(axis=1).sum())
    duplicates = int(df.duplicated(keys, keep=False).sum())
    if missing or duplicates:
        raise ValueError(f"{name}: {missing} rows with missing key, {duplicates} rows with duplicate key")


def presentation(df):
    return df[COURSE[0]].astype(str) + "_" + df[COURSE[1]].astype(str)


def prepared_extent(cfg, longest_course):
    lengths = [*cfg["fixed_days"], int(cfg["main_window"].removesuffix("d"))]
    fractions = cfg["course_fractions"]
    if fractions:
        lengths.append(int(np.ceil(max(fractions) * longest_course)))
    return max(lengths)


def prepare(raw, cache, cfg):
    if cache.exists():
        raise FileExistsError(f"Cache already exists: {cache}. Use an empty path for a fresh prepare.")
    for name in SCHEMA:
        if not (raw / name).is_file():
            raise FileNotFoundError(f"Missing {raw / name}; use fetch or pass the existing raw directory")
    info, reg, vle, course = (pd.read_csv(raw / name, usecols=SCHEMA[name], na_values=["?"]) for name in list(SCHEMA)[:4])
    for df, keys, name in [(info, LEARNER, "studentInfo"), (reg, LEARNER, "studentRegistration"),
                           (vle, [*COURSE, "id_site"], "vle"), (course, COURSE, "courses")]:
        key_checks(df, keys, name)
    if course["module_presentation_length"].isna().any() or (course["module_presentation_length"] <= 0).any():
        raise ValueError("Course length must be positive")
    if not set(info.final_result.unique()) <= OUTCOMES:
        raise ValueError(f"Unexpected outcome labels: {info.final_result.unique()}")
    if not course[COURSE].astype(str).apply(lambda col: col.str.fullmatch(r"[A-Za-z0-9]+")).all().all():
        raise ValueError("Invalid presentation identifier")
    enroll = info.merge(reg, on=LEARNER, how="left", validate="one_to_one", indicator="registration_match")
    enroll = enroll.merge(course, on=COURSE, how="left", validate="many_to_one")
    if enroll.module_presentation_length.isna().any():
        raise ValueError("StudentInfo has enrollments without a known course")
    enroll[COURSE_ID] = presentation(enroll)
    course[COURSE_ID] = presentation(course)
    vle[COURSE_ID] = presentation(vle)
    longest = prepared_extent(cfg, course.module_presentation_length.max())
    enroll["known_exposure"] = enroll.date_registration.notna() & (
        enroll.final_result.ne("Withdrawn") | enroll.date_unregistration.notna())
    enroll["start"] = enroll.date_registration.fillna(0).clip(lower=0).astype("int64")
    # Date of deregistration is included, matching the planned date <= unregistration rule.
    enroll["end"] = np.minimum(enroll.date_unregistration.fillna(longest - 1) + 1,
                               enroll.module_presentation_length).astype("int64")
    counts = Counter()
    cache.mkdir(parents=True)
    enroll.to_csv(cache / "enrollments.csv", index=False)
    vle.to_csv(cache / "resources.csv", index=False)
    paths = {p: cache / f"{p}.csv" for p in course[COURSE_ID]}
    for index, df in enumerate(pd.read_csv(raw / "studentVle.csv", usecols=SCHEMA["studentVle.csv"],
                                           chunksize=cfg["chunksize"], na_values=["?"]), 1):
        counts["raw_event_rows"] += len(df)
        numeric = [*LEARNER, "id_site", "date", "sum_click"]
        valid = df[numeric].notna().all(axis=1)
        counts["missing_event_field_rows"] += int((~valid).sum())
        df = df.loc[valid].copy()
        for name in ("id_student", "id_site", "date", "sum_click"):
            if (df[name].mod(1) != 0).any():
                raise ValueError(f"Non-integral {name} in studentVle.csv")
            df[name] = df[name].astype("int64")
        if (df.sum_click < 0).any():
            raise ValueError("Negative clicks in studentVle.csv")
        counts["zero_click_rows"] += int(df.sum_click.eq(0).sum())
        df = df.loc[df.sum_click.gt(0) & df.date.between(0, longest - 1)]
        counts["positive_rows_in_cache_window"] += len(df)
        df = df.merge(enroll[[*LEARNER, COURSE_ID, "known_exposure", "start", "end"]],
                      on=LEARNER, how="left", validate="many_to_one")
        counts["unmatched_enrollment_rows_in_window"] += int(df[COURSE_ID].isna().sum())
        counts["unknown_exposure_rows_in_window"] += int(df.known_exposure.eq(False).sum())
        registered = df.known_exposure.eq(True) & (df.date >= df.start) & (df.date < df.end)
        counts["outside_exposure_rows_in_window"] += int((df.known_exposure.eq(True) & ~registered).sum())
        df = df.loc[registered].merge(
            vle[[*COURSE, "id_site", "activity_type"]], on=[*COURSE, "id_site"],
            how="left", validate="many_to_one")
        counts["retained_rows_without_activity_type"] += int(df.activity_type.isna().sum())
        # A missing type does not erase a positive recorded click or its resource identity.
        df = df.rename(columns={"id_student": "user", "id_site": "site", "date": "day",
                                "activity_type": "type", "sum_click": "clicks"})
        df["original"] = df.site
        counts["retained_event_rows_before_aggregation"] += len(df)
        for p, part in df.groupby(COURSE_ID, sort=False):
            target = paths[p]
            part[EVENT].to_csv(target, mode="a", index=False, header=not target.exists())
        if index % 5 == 0:
            print(f"Read {counts['raw_event_rows']:,} studentVle rows", flush=True)
    duplicates = 0
    for target in paths.values():
        if not target.exists():
            pd.DataFrame(columns=EVENT).to_csv(target.with_suffix(".csv.gz"), index=False)
            continue
        df = pd.read_csv(target)
        grouped = df.groupby(EVENT[:-1], as_index=False, dropna=False, sort=True)["clicks"].sum()
        duplicates += len(df) - len(grouped)
        grouped.to_csv(target.with_suffix(".csv.gz"), index=False)
        target.unlink()
    write_json(cache / "audit.json", {
        "raw_directory": str(raw.resolve()),
        "input_sha256": {name: hash_file(raw / name) for name in SCHEMA},
        "n_presentations": len(course), "n_enrollments": len(enroll),
        "n_learners": enroll.id_student.nunique(),
        "n_repeat_learners": int(enroll.id_student.value_counts().gt(1).sum()),
        "unmatched_registration": int(enroll.registration_match.ne("both").sum()),
        "missing_registration_date": int(enroll.date_registration.isna().sum()),
        "withdrawn_missing_withdrawal_date": int((enroll.final_result.eq("Withdrawn") &
                                                  enroll.date_unregistration.isna()).sum()),
        "missing_both_resource_weeks": int((vle.week_from.isna() & vle.week_to.isna()).sum()),
        "resource_rows": len(vle), "cache_max_day_exclusive": longest,
        "merged_cross_chunk_and_duplicate_event_rows": duplicates,
        "event_counts": dict(counts),
    })
    print(f"Cache prepared: {cache}", flush=True)


def load_panel(cache, meta, label, cohort, ids=None):
    p = meta[COURSE_ID].iat[0]
    length = int(meta.module_presentation_length.iat[0])
    end = int(label[:-1]) if label.endswith("d") else int(np.ceil(int(label.removesuffix("%len")) / 100 * length))
    end = min(end, length)
    panel = meta.copy().rename(columns={"id_student": "user"}).set_index("user").sort_index()
    panel["stop"] = panel["end"].clip(upper=end)
    panel["eligible_days"] = (panel.stop - panel.start).clip(lower=0).where(panel.known_exposure)
    entered = panel.eligible_days.gt(0)
    kept = entered if cohort == "exposed" else entered & panel.start.eq(0) & panel.stop.eq(end)
    if ids is not None:
        kept &= panel.index.isin(ids)
    n_eligible = int(entered.sum())
    panel = panel.loc[kept].copy()
    events = pd.read_csv(cache / f"{p}.csv.gz", dtype={
        "user": "int64", "day": "int64", "site": "int64", "original": "int64", "clicks": "int64"})
    events = events.loc[events.day.lt(end) & events.user.isin(panel.index)].copy()
    flow = {"presentation": p, "window": label, "actual_window_days": end, "cohort": cohort,
            "registrations": len(meta), "unknown_exposure": int((~meta.known_exposure).sum()),
            "known_no_window_exposure": int(meta.known_exposure.sum()) - n_eligible,
            "positive_exposure": n_eligible, "scored": len(panel),
            "zero_activity_scored": len(panel) - events.user.nunique(), "activity_rows": len(events)}
    return panel, events, flow
