"""DEV ANALYSIS ONLY (forbidden by Codabench rule 1 for any submission): paired comparison of C1b encoders vs mDeBERTa.

Uses the reference files' pair links (scoring/resampling only) and per-instance out-of-fold / dev predictions.
Torch-free. Not imported by any submission code (tests/test_rule1.py).

    python -m dico_nli.analysis.paired_dev --runs mdeberta=DIR xlmr_large=DIR ... --reference mdeberta --root data/task-repo --out summary_c1b.json

DIR = the per-model directory holding jobs/plain_l0/*.json and oof/plain_l0/track<N>/s<seed>_fdev.csv.
Selection (protocol): weighted F1 AND HardCons, never SoftCons. Kill rule: no model beats the reference by more than
1 reference seed SD on grouped-CV wF1 AND HardCons (mean over EN/ES/EU) -> park encoder swapping.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics as st
from pathlib import Path

import numpy as np

LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
LIDX = {l: i for i, l in enumerate(LABELS)}
ARM = "plain_l0"
MONO = (1, 2, 3)


def metrics_weighted(gold: np.ndarray, pred: np.ndarray, w: np.ndarray, p1: np.ndarray, p2: np.ndarray, pw: np.ndarray):
    """(weighted F1, HardCons) with instance weights w and reversible-pair weights pw (same definitions as the official scorer)."""
    k = len(LABELS)
    conf = np.bincount(gold * k + pred, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(conf); sup = conf.sum(1); prd = conf.sum(0)
    prec = np.divide(tp, prd, out=np.zeros(k), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    wf1 = float((sup / sup.sum() * f1).sum())
    ok = (pred[p1] == gold[p1]) & (pred[p2] == gold[p2])
    return wf1, float((pw * ok).sum() / pw.sum())


def build_reference(rows: list[dict]):
    """rows = reference csv rows. Returns ids, gold idx, cluster idx per instance, pair index arrays (p1, p2), pair cluster idx."""
    ids = [r["instance_id"] for r in rows]
    pos = {i: n for n, i in enumerate(ids)}
    gold = np.array([LIDX[r["label"]] for r in rows])
    cl_ids = {c: n for n, c in enumerate(sorted({r["pair_id"] for r in rows}))}
    cl = np.array([cl_ids[r["pair_id"]] for r in rows])
    p1, p2, seen = [], [], set()
    for r in rows:
        rv = r.get("reverse_pair_id") or ""
        if rv and rv in pos:
            key = frozenset((r["instance_id"], rv))
            if key not in seen:
                seen.add(key); p1.append(pos[r["instance_id"]]); p2.append(pos[rv])
    p1, p2 = np.array(p1, dtype=int), np.array(p2, dtype=int)
    return ids, gold, cl, p1, p2, len(cl_ids)


def read_pred(path: Path, ids: list[str]) -> np.ndarray:
    lab = {r["instance_id"]: r["label"] for r in csv.DictReader(path.open(encoding="utf-8"))}
    return np.array([LIDX[lab[i]] for i in ids])


def paired_bootstrap(gold, cl, p1, p2, ncl, preds_a: list[np.ndarray], preds_b: list[np.ndarray], B: int = 2000, seed: int = 0):
    """Cluster (pair_id) bootstrap of mean-over-seeds metric differences A - B. Same resample for both models and all seeds."""
    rng = np.random.default_rng(seed)
    pcl = cl[p1]
    obs_w, obs_pw = np.ones(len(gold)), np.ones(len(p1))
    def mean_metrics(preds, w, pw):
        r = np.array([metrics_weighted(gold, p, w, p1, p2, pw) for p in preds]); return r.mean(0)
    base = mean_metrics(preds_a, obs_w, obs_pw) - mean_metrics(preds_b, obs_w, obs_pw)
    diffs = np.empty((B, 2))
    for b in range(B):
        cnt = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float)
        w, pw = cnt[cl], cnt[pcl]
        diffs[b] = mean_metrics(preds_a, w, pw) - mean_metrics(preds_b, w, pw)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return {"diff_wF1": float(base[0]), "ci_wF1": [float(lo[0]), float(hi[0])],
            "diff_HardCons": float(base[1]), "ci_HardCons": [float(lo[1]), float(hi[1])],
            "p_wF1_le0": float((diffs[:, 0] <= 0).mean()), "p_HardCons_le0": float((diffs[:, 1] <= 0).mean())}


def sign_flip_p(d: list[float]) -> float:
    """Exact two-sided paired sign-flip test on per-seed differences (n <= 12 seeds)."""
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(sum(d))
    tot = sum(1 for s in itertools.product((1, -1), repeat=n) if abs(sum(x * y for x, y in zip(s, d))) >= obs - 1e-12)
    return tot / 2 ** n


def load_cv(dirpath: Path) -> dict:
    """{track: {seed: {metric: mean over folds}}} and {track: {seed: dev scores}} from jobs/plain_l0/*.json."""
    cv, dev = {}, {}
    for p in sorted((Path(dirpath) / "jobs" / ARM).glob("t*.json")):
        r = json.loads(p.read_text())
        if r.get("smoke"):
            continue
        (dev if r["fold"] == "dev" else cv).setdefault(r["track"], {}).setdefault(r["seed"], []).append(r["scores"])
    mean = lambda d: {t: {s: {m: st.mean(x[m] for x in v) for m in ("weighted_f1", "hard_cons", "soft_cons")} for s, v in ss.items()} for t, ss in d.items()}
    return {"cv": mean(cv), "dev": mean(dev), "folds": {t: {s: len(v) for s, v in ss.items()} for t, ss in cv.items()}}


def seed_series(cvd: dict, metric: str, tracks=MONO, complete_folds: int = 5) -> dict[int, float]:
    """Per-seed mean over `tracks` of the CV metric; only seeds complete (all folds) on every track."""
    seeds = None
    for t in tracks:
        ok = {s for s, m in cvd["cv"].get(t, {}).items() if cvd["folds"][t][s] >= complete_folds}
        seeds = ok if seeds is None else seeds & ok
    return {s: st.mean(cvd["cv"][t][s][metric] for t in tracks) for s in sorted(seeds or [])}


def compare_cv(ref: dict, other: dict, tracks=MONO) -> dict:
    res = {}
    for name, m in (("wF1", "weighted_f1"), ("HardCons", "hard_cons")):
        a, b = seed_series(other, m, tracks), seed_series(ref, m, tracks)
        seeds = sorted(set(a) & set(b))
        d = [a[s] - b[s] for s in seeds]
        sd = st.stdev([b[s] for s in seeds]) if len(seeds) > 1 else float("nan")
        res[name] = {"n_seeds": len(seeds), "ref_mean": st.mean(b[s] for s in seeds) if seeds else None,
                     "mean": st.mean(a[s] for s in seeds) if seeds else None,
                     "gain": st.mean(d) if d else None, "ref_seed_sd": sd, "gain_over_1sd": bool(d and st.mean(d) > sd),
                     "sign_flip_p": sign_flip_p(d), "seed_diffs": d}
    res["beats_ref_by_1sd_on_both"] = bool(res["wF1"]["gain_over_1sd"] and res["HardCons"]["gain_over_1sd"])
    return res


def dev_paired(ref_dir: Path, other_dir: Path, root: Path, tracks=MONO, B: int = 2000) -> dict:
    out = {}
    for t in tracks:
        refp = root / "final_data" / "dev" / f"dico_nli_dev_track{t}_reference.csv"
        if not refp.exists():
            continue
        ids, gold, cl, p1, p2, ncl = build_reference(list(csv.DictReader(refp.open(encoding="utf-8-sig"))))
        def preds(d):
            return {int(p.stem.split("_")[0][1:]): read_pred(p, ids) for p in sorted((Path(d) / "oof" / ARM / f"track{t}").glob("s*_fdev.csv"))}
        a, b = preds(other_dir), preds(ref_dir)
        seeds = sorted(set(a) & set(b))
        if seeds:
            out[f"track{t}"] = dict(paired_bootstrap(gold, cl, p1, p2, ncl, [a[s] for s in seeds], [b[s] for s in seeds], B), seeds=seeds)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="key=dir pairs")
    ap.add_argument("--reference", default="mdeberta")
    ap.add_argument("--root", type=Path, default=Path("data/task-repo"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    dirs = dict(x.split("=", 1) for x in a.runs)
    data = {k: load_cv(Path(v)) for k, v in dirs.items()}
    ref = data[a.reference]
    summary = {"reference": a.reference, "models": {}}
    for k in dirs:
        entry = {"cv_mean_EN_ES_EU": {m: seed_series(data[k], m) for m in ("weighted_f1", "hard_cons")},
                 "dev_per_track": {f"track{t}": {s: v for s, v in ss.items()} for t, ss in data[k]["dev"].items()}}
        if k != a.reference:
            entry["vs_reference_cv"] = compare_cv(ref, data[k])
            entry["vs_reference_dev_bootstrap"] = dev_paired(Path(dirs[a.reference]), Path(dirs[k]), a.root, B=a.boot)
        summary["models"][k] = entry
    others = [k for k in dirs if k != a.reference]
    summary["decision"] = {"promote_candidates": [k for k in others if summary["models"][k]["vs_reference_cv"]["beats_ref_by_1sd_on_both"]]}
    summary["decision"]["park_encoder_swapping_go_c2_llm_lora"] = not summary["decision"]["promote_candidates"]
    text = json.dumps(summary, indent=2, default=float)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
