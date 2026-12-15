"""Command-line entry points for data and experiments."""
import argparse
import json
from pathlib import Path

from .data import fetch, prepare


def config(path, profile):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for name in ("split_rates", "low_fractions", "course_fractions"):
        v = cfg[name]
        if not all(0 < x < 1 for x in v) or len(v) != len(set(v)):
            raise ValueError(f"{name} must contain distinct fractions in (0,1)")
    for name in ("split_rates","low_fractions"):
        if not cfg[name]:
            raise ValueError(f"{name} cannot be empty")
    for key in ("split_repeats","bootstrap_repeats","chunksize","e7_holdout_modules"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if len({cfg[k] for k in ("seed","selection_seed","test_seed")}) != 3:
        raise ValueError("Analysis, selection and test seeds must differ")
    if not cfg["main_window"].endswith("d") or int(cfg["main_window"][:-1]) <= 0:
        raise ValueError("main_window must be a positive number of days followed by d")
    if not all(type(x) is int and x > 0 for x in cfg["fixed_days"]):
        raise ValueError("fixed_days must contain positive integers")
    if profile == "smoke":
        cfg.update(fixed_days=[int(cfg["main_window"][:-1])], course_fractions=[],
                   split_repeats=2, bootstrap_repeats=30)
    return cfg


def argument_parser():
    p = argparse.ArgumentParser(prog="python -m dapa")
    p.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    sub = p.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("fetch", help="Download OULAD from UCI or unpack an existing ZIP")
    dl.add_argument("--raw", type=Path, default=Path("data/raw/oulad"))
    dl.add_argument("--zip", type=Path)
    prep = sub.add_parser("prepare", help="Validate raw CSVs and build the course cache")
    prep.add_argument("--raw", type=Path, default=Path("data/raw/oulad"))
    prep.add_argument("--cache", type=Path, default=Path("data/processed/oulad"))
    exp = sub.add_parser("run", help="Run E1–E8 with the frozen config")
    exp.add_argument("--cache", type=Path, default=Path("data/processed/oulad"))
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--profile", choices=("main","smoke"), default="main")
    exp.add_argument("--protocol", choices=("advanced","legacy"), default="advanced")
    return p


def main():
    p = argument_parser()
    args = p.parse_args()
    try:
        if args.command == "fetch":
            fetch(args.raw,args.zip)
        elif args.command == "prepare":
            prepare(args.raw,args.cache,config(args.config,"main"))
        elif args.command == "run":
            if args.protocol == "advanced":
                from .advanced import run
            else:
                from .experiment import run
            run(args.cache,args.out,config(args.config,args.profile),args.profile)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        p.exit(2,f"{e}\n")


if __name__ == "__main__":
    main()
