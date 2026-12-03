"""DEV ANALYSIS ONLY: C2 kill/promote decision (LoRA LLM vs mDeBERTa plain), computed offline from finished result dirs.

    python -m dico_nli.analysis.c2_decide --c2 results/c2_s1 results/c2_s2 results/c2_s3 --runs-csv runs.csv

Pre-declared rule (PROTOCOL.md change log 2026-12-03): the LLM line continues only if, on the mean of EN/ES/EU, the LLM beats mDeBERTa plain
(C1b re-run, same seeds 42/123/2024, same folds) by MORE than 1 SD of the mDeBERTa per-seed score (SD over its 5 seeds, mean-over-tracks)
on BOTH grouped-CV weighted F1 and HardCons. Otherwise park the LLM line and promote mDeBERTa.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

from ..c1 import run as c1run

METRICS = ("weighted_f1", "hard_cons")
TRACKS = (1, 2, 3)


def llm_seed_scores(dirs: list[Path]) -> tuple[dict, dict, set]:
    """({(track, seed): {metric: mean over folds}}, {(track, seed): dev scores}, models) from c2 result dirs."""
    cv, dev, models = {}, {}, set()
    acc: dict = {}
    for d in dirs:
        for r in c1run.load_jobs(d):
            if r.get("smoke"):
                continue
            models.add(f"{r.get('model')}")
            key = (r["track"], r["seed"], "dev" if r["fold"] == "dev" else "cv")
            acc.setdefault(key, []).append(r["scores"])
    for (t, s, kind), v in acc.items():
        m = {k: st.mean(x[k] for x in v) for k in METRICS}
        (dev if kind == "dev" else cv)[(t, s)] = m
        if kind == "cv":
            m["n_folds"] = len(v)
    return cv, dev, models


def reference_scores(runs_csv: Path, variant: str) -> dict:
    """{(track, seed): {metric: value}} of the grouped-CV per-seed means in runs.csv."""
    ref: dict = {}
    with runs_csv.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "cv5_grouped_train+dev" and r["metric"] in METRICS and r["variant"].startswith(variant + "@track"):
                ref.setdefault((int(r["variant"].rsplit("track", 1)[1]), int(r["seed"])), {})[r["metric"]] = float(r["value"])
    return ref


def decide(llm_cv: dict, ref: dict, seeds=(42, 123, 2024), ref_seeds=(42, 123, 2024, 7, 99), folds: int = 5) -> dict:
    out = {"rule": "LLM beats mDeBERTa by > 1 reference seed SD on BOTH CV wF1 and HardCons (mean EN/ES/EU, same seeds)", "complete": True, "problems": []}
    for t in TRACKS:
        for s in seeds:
            if (t, s) not in llm_cv:
                out["complete"] = False; out["problems"].append(f"missing LLM track{t} seed{s}")
            elif llm_cv[(t, s)].get("n_folds", folds) != folds:
                out["complete"] = False; out["problems"].append(f"LLM track{t} seed{s} has {llm_cv[(t, s)]['n_folds']}/{folds} folds")
    for t in TRACKS:
        for s in ref_seeds:
            if (t, s) not in ref:
                out["complete"] = False; out["problems"].append(f"missing reference track{t} seed{s}")
    if not out["complete"]:
        out["decision"] = "INCOMPLETE: no decision"
        return out
    res = {}
    for m in METRICS:
        llm_s = [st.mean(llm_cv[(t, s)][m] for t in TRACKS) for s in seeds]
        ref_same = [st.mean(ref[(t, s)][m] for t in TRACKS) for s in seeds]
        ref_all = [st.mean(ref[(t, s)][m] for t in TRACKS) for s in ref_seeds]
        sd = st.stdev(ref_all)
        diff = st.mean(llm_s) - st.mean(ref_same)
        res[m] = dict(llm_mean=round(st.mean(llm_s), 4), ref_mean_same_seeds=round(st.mean(ref_same), 4), diff=round(diff, 4),
                      ref_seed_sd=round(sd, 4), beats=bool(diff > sd),
                      per_track_diff={f"track{t}": round(st.mean(llm_cv[(t, s)][m] - ref[(t, s)][m] for s in seeds), 4) for t in TRACKS})
    out["metrics"] = res
    out["promote_llm"] = all(res[m]["beats"] for m in METRICS)
    out["decision"] = ("CONTINUE LLM LINE (beats mDeBERTa by > 1 SD on both metrics; next: 5 seeds, then compare on dev)" if out["promote_llm"] else
                       "PARK LLM LINE; promote mDeBERTa plain to the candidate (plan 5 seeds + final submission format incl. description.txt)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2", type=Path, nargs="+", required=True, help="result dirs (one per session)")
    ap.add_argument("--runs-csv", type=Path, default=Path("runs.csv"))
    ap.add_argument("--reference", default="c1b_mdeberta_plain_l0")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cv, dev, models = llm_seed_scores(a.c2)
    res = decide(cv, reference_scores(a.runs_csv, a.reference))
    res["models_seen"] = sorted(models)
    if len(models) > 1:
        res["problems"].append(f"more than one LLM configuration across sessions: {sorted(models)} (comparison is not like-for-like)")
    res["official_dev_mean_per_track"] = {f"track{t}": {m: round(st.mean(dev[(t, s)][m] for s in {k[1] for k in dev if k[0] == t}), 4) for m in METRICS}
                                          for t in TRACKS if any(k[0] == t for k in dev)}
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
