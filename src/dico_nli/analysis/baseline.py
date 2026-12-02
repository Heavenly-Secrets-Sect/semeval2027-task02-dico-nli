"""DEV ANALYSIS ONLY, forbidden by Codabench rule 1 for any submission (link_reverses, joint decode, layout rule).

Baseline pipeline: grouped CV on train+dev, official-dev check, prediction files.

    python -m dico_nli.analysis.baseline --out results/baseline

Run from the repo root with PYTHONPATH=src (see README).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import random
import statistics as st
import subprocess
from pathlib import Path

import numpy as np

from .. import data
from ..evalutil import data_hash, git_sha, grouped_folds, merged_reference, ms, score
from ..models import TfidfLR, constant_proba, swap_augment
from .decode import decode
from .links import link_reverses

# variant -> (model, swap-augment, joint, struct)
VARIANTS = {
    "const_majority": ("majority", False, False, False),
    "const_equivalence": ("equiv", False, False, False),
    "tfidf_lr": ("lr", False, False, False),
    "tfidf_lr_swap": ("lr", True, False, False),
    "tfidf_lr_swap_joint": ("lr", True, True, False),
    "tfidf_lr_swap_joint_struct": ("lr", True, True, True),
}
METRICS = ("weighted_f1", "hard_cons", "soft_cons")
RUN_FIELDS = "run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(",")


def load(root: Path, split: str, track: int):
    rows = data.read_rows(data.split_path(root, split, track))
    return rows, link_reverses(rows)


def predict_variant(name: str, train: list[dict], test: list[dict], test_rev: list[int], seed: int) -> list[str]:
    """Fit on `train` rows, return one label per `test` row."""
    kind, swap, joint, struct = VARIANTS[name]
    t1, t2, y = [r["text1"] for r in train], [r["text2"] for r in train], [r["label"] for r in train]
    q1, q2 = [r["text1"] for r in test], [r["text2"] for r in test]
    if kind in ("majority", "equiv"):
        label = max(sorted(set(y)), key=y.count) if kind == "majority" else "EQUIVALENCE"
        return [label] * len(test)
    if swap:
        t1, t2, y = swap_augment(t1, t2, y)
    m = TfidfLR(seed=seed).fit(t1, t2, y)
    return decode(m.predict_proba(q1, q2), m.classes, test_rev, joint=joint, struct=struct)


def cv_track(root, track, variants, seeds, k, tmp: Path):
    tr, _ = load(root, "train", track)
    dv, _ = load(root, "dev", track)
    allrows = tr + dv
    gold = merged_reference(root, track, tmp / f"all_track{track}_reference.csv")
    res = {v: {s: [] for s in seeds} for v in variants}
    for s in seeds:
        for held in grouped_folds([r["pair_id"] for r in allrows], k, s):
            test = [r for r in allrows if r["pair_id"] in held]
            train = [r for r in allrows if r["pair_id"] not in held]
            rev = link_reverses(test)
            ids = {r["instance_id"] for r in test}
            for v in variants:
                pred = dict(zip((r["instance_id"] for r in test), predict_variant(v, train, test, rev, s)))
                res[v][s].append(score(root, gold, pred, ids))
    return res


def dev_track(root, track, variants, out: Path, seed=42):
    tr, _ = load(root, "train", track)
    dv, rev = load(root, "dev", track)
    gold = data.split_path(root, "dev", track, "reference")
    res = {}
    for v in variants:
        labels = predict_variant(v, tr, dv, rev, seed)
        path = out / v / f"dev_track{track}_predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["instance_id", "label"])
            w.writerows((r["instance_id"], lab) for r, lab in zip(dv, labels))
        res[v] = score(root, gold, {r["instance_id"]: lab for r, lab in zip(dv, labels)})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/baseline"))
    ap.add_argument("--tracks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--cycle", default="C0")
    ap.add_argument("--runs-csv", type=Path, help="append one row per metric/run to this file")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    summary, runs = {}, []
    meta = dict(date=datetime.date.today().isoformat(), commit=git_sha(), cycle=a.cycle, gpu_hours=0, data_hash=data_hash(a.root))
    for t in a.tracks:
        cv = cv_track(a.root, t, a.variants, a.seeds, a.folds, a.out)
        dev = dev_track(a.root, t, a.variants, a.out / "dev_predictions")
        for v in a.variants:
            seed_means = {s: {m: st.mean(f[m] for f in cv[v][s]) for m in METRICS} for s in a.seeds}
            summary[f"{v}@track{t}"] = {
                "cv": {m: ms([seed_means[s][m] for s in a.seeds]) for m in METRICS},
                "dev": {m: round(dev[v][m], 4) for m in METRICS},
            }
            for s in a.seeds:
                for m in METRICS:
                    runs.append(dict(meta, variant=f"{v}@track{t}", seed=s, split=f"cv{a.folds}_grouped_train+dev", fold="mean", metric=m, value=round(seed_means[s][m], 4), notes="mean over folds"))
            for m in METRICS:
                runs.append(dict(meta, variant=f"{v}@track{t}", seed=42, split="dev_official", fold="", metric=m, value=round(dev[v][m], 4), notes="train->dev; deterministic"))
        print(f"track {t} done", flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    for key, val in summary.items():
        print(f"{key:42s} CV wF1 {val['cv']['weighted_f1']} Hard {val['cv']['hard_cons']} Soft {val['cv']['soft_cons']} | dev {val['dev']}")
    if a.runs_csv:
        new = not a.runs_csv.exists() or a.runs_csv.stat().st_size == 0
        with a.runs_csv.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
            if new:
                w.writeheader()
            for i, r in enumerate(runs):
                w.writerow({"run_id": f"{a.cycle}-{i:04d}", **{k: r.get(k, "") for k in RUN_FIELDS if k != "run_id"}})


if __name__ == "__main__":
    main()
