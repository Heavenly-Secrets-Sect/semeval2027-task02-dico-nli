"""DEV ANALYSIS ONLY (offline, no GPU, from stored predictions): C3 cross-paradigm rows, EXPLORATORY / POST-HOC.

    python -m dico_nli.analysis.c3_offline --mdeberta DIR --llm DIR [DIR ...] --root data/task-repo --out results/c3_offline

DIR (mdeberta) = the C1b model dir holding oof/plain_l0/track<t>/s<seed>_f<fold>.csv; DIR (llm) = C2 session dirs holding
oof/llm_lora/track<t>/... (one per track). Seeds 42/123/2024 (the LLM's), tracks EN/ES/EU.
c3-r4 P3 (PROTOCOL 2026-12-05, EU only): `--llm-arm latxa8b_lora --tracks 3 --seeds 42 123 2024 7 99` (Latxa dirs = c3-r3 s5 and
c3-r4 s1); "mean_EN_ES_EU" is then the EU value and `per_seed` holds the per-seed scores for the 5/5-seeds condition.

Rows (both are per-instance functions of the two systems' probabilities for that instance, so they would be rule-1-safe):
  ens_qwen7b_mdeberta_avg : equal-weight probability average (fixed 0.5/0.5, nothing tuned), per seed.
  hybrid_lang_cv          : per track, the system in {mdeberta, llm} with the higher grouped-CV mean wF1 (tie HardCons).
The hybrid rule is evaluated on CV out-of-fold predictions ONLY and written to hybrid_rule.json BEFORE any dev file is read
(the code enforces the order). Post-hoc caveat: the C2 CV and dev numbers were already seen when this rule was written down,
so neither row is pre-registered (PROTOCOL.md change log 2026-12-03); the hybrid's CV score is selected on the same CV.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import tempfile
import time
from pathlib import Path

from .. import data
from ..evalutil import merged_reference, score

CLASSES = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
TRACKS = (1, 2, 3)
SEEDS = (42, 123, 2024)
FOLDS = 5
SYSTEMS = ("mdeberta", "llm", "ens")


def read_oof(path: Path) -> dict[str, list[float]]:
    with path.open(encoding="utf-8") as fh:
        return {r["instance_id"]: [float(r[f"p_{c}"]) for c in CLASSES] for r in csv.DictReader(fh)}


def avg(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError(f"instance sets differ ({len(set(a) ^ set(b))} ids): the two systems were not run on the same folds")
    return {i: [(x + y) / 2 for x, y in zip(a[i], b[i])] for i in a}


def labels(p: dict) -> dict[str, str]:
    return {i: CLASSES[max(range(4), key=lambda k: v[k])] for i, v in p.items()}


def find(dirs: list[Path], arm: str, t: int, name: str) -> Path:
    for d in dirs:
        p = d / "oof" / arm / f"track{t}" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{arm} track{t} {name} not under {dirs}")


def seed_scores(root: Path, gold: Path, mdirs, ldirs, t: int, s: int, folds, subset_from_file: bool, llm_arm: str = "llm_lora") -> dict:
    """{system: {metric: mean over the given folds}} for one track and seed."""
    acc = {k: [] for k in SYSTEMS}
    for f in folds:
        m = read_oof(find(mdirs, "plain_l0", t, f"s{s}_f{f}.csv"))
        l = read_oof(find(ldirs, llm_arm, t, f"s{s}_f{f}.csv"))
        e = avg(m, l)
        sub = set(m) if subset_from_file else None
        for k, p in (("mdeberta", m), ("llm", l), ("ens", e)):
            acc[k].append(score(root, gold, labels(p), sub))
    return {k: {mm: st.mean(x[mm] for x in v) for mm in ("weighted_f1", "hard_cons", "soft_cons")} for k, v in acc.items()}


def summarise(per_seed: dict) -> dict:
    """per_seed[t][s][system][metric] -> {system: {track: {metric: [mean, sd]}, "mean_EN_ES_EU": {...}}}."""
    out = {}
    for k in list(next(iter(next(iter(per_seed.values())).values())).keys()):
        row = {}
        for t, by_s in per_seed.items():
            row[f"track{t}"] = {m: [round(st.mean(by_s[s][k][m] for s in by_s), 4), round(st.stdev([by_s[s][k][m] for s in by_s]), 4) if len(by_s) > 1 else 0.0]
                                for m in ("weighted_f1", "hard_cons", "soft_cons")}
        seeds = sorted(next(iter(per_seed.values())))
        row["mean_EN_ES_EU"] = {m: [round(st.mean(st.mean(per_seed[t][s][k][m] for t in per_seed) for s in seeds), 4),
                                    round(st.stdev([st.mean(per_seed[t][s][k][m] for t in per_seed) for s in seeds]), 4) if len(seeds) > 1 else 0.0]
                                for m in ("weighted_f1", "hard_cons")}
        out[k] = row
    return out


def hybrid_rule(cv: dict, tracks=TRACKS) -> dict:
    """Per track: the base system (mdeberta or llm) with the higher CV mean wF1; tie -> HardCons; tie -> mdeberta."""
    rule = {}
    for t in tracks:
        key = lambda k: (cv[k][f"track{t}"]["weighted_f1"][0], cv[k][f"track{t}"]["hard_cons"][0], k == "mdeberta")
        rule[f"track{t}"] = max(("mdeberta", "llm"), key=key)
    return rule


def add_hybrid(per_seed: dict, rule: dict) -> None:
    for t, by_s in per_seed.items():
        for s in by_s:
            by_s[s]["hybrid"] = by_s[s][rule[f"track{t}"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdeberta", type=Path, nargs="+", required=True)
    ap.add_argument("--llm", type=Path, nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/c3_offline"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="c3-r2 pre-registered ensemble: 42 123 2024 7 99")
    ap.add_argument("--llm-arm", default="llm_lora", help="oof arm dir of the LLM member (c3-r4 P3: latxa8b_lora)")
    ap.add_argument("--tracks", type=int, nargs="+", default=list(TRACKS), help="c3-r4 P3: 3 (EU only)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="c3off_"))
    # ---- 1. grouped CV (out-of-fold) only
    cv_seed = {t: {s: seed_scores(a.root, merged_reference(a.root, t, scratch / f"ref{t}.csv"), a.mdeberta, a.llm, t, s, range(FOLDS), True, a.llm_arm)
                   for s in a.seeds} for t in a.tracks}
    rule = hybrid_rule(summarise(cv_seed), a.tracks)
    (a.out / "hybrid_rule.json").write_text(json.dumps(dict(rule=rule, fixed_at=time.strftime("%Y-%m-%dT%H:%M:%S"), from_="grouped-CV OOF only",
                                                             note="written before any dev file was read by this script"), indent=2))
    add_hybrid(cv_seed, rule)
    cv = summarise(cv_seed)
    # ---- 2. official dev, read only after the rule file exists
    assert (a.out / "hybrid_rule.json").exists()
    dev_seed = {t: {s: seed_scores(a.root, data.split_path(a.root, "dev", t, "reference"), a.mdeberta, a.llm, t, s, ["dev"], False, a.llm_arm)
                    for s in a.seeds} for t in a.tracks}
    add_hybrid(dev_seed, rule)
    dev = summarise(dev_seed)
    res = dict(status="EXPLORATORY / POST-HOC (see module docstring)", seeds=list(a.seeds), tracks=list(a.tracks), llm_arm=a.llm_arm,
               hybrid_rule=rule, cv=cv, dev=dev, per_seed=dict(cv={str(t): {str(s): v for s, v in b.items()} for t, b in cv_seed.items()},
                                                               dev={str(t): {str(s): v for s, v in b.items()} for t, b in dev_seed.items()}),
               seconds=round(time.time() - t0, 1))
    (a.out / "c3_offline.json").write_text(json.dumps(res, indent=2))
    for split, tab in (("CV", cv), ("dev", dev)):
        for k, row in tab.items():
            cells = " | ".join(f"track{t}: {row[f'track{t}']['weighted_f1'][0]:.3f}/{row[f'track{t}']['hard_cons'][0]:.3f}" for t in a.tracks)
            m = row["mean_EN_ES_EU"]
            print(f"{split:3s} {k:9s} {cells} | mean {m['weighted_f1'][0]:.3f}±{m['weighted_f1'][1]:.3f}/{m['hard_cons'][0]:.3f}±{m['hard_cons'][1]:.3f}")
    print(f"hybrid rule (CV only): {rule}; {res['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
