"""C3 prompted LLM rows (no training): zero-shot (`k`=0) and few-shot with k fixed exemplars from the training part of each job.

Rule 1: one prompt per instance = fixed prefix (system legend + the job's k exemplars, identical for every evaluated instance)
+ the instance's own two phrases. Exemplars are drawn only from the job's TRAINING rows (never from the evaluated fold).
Class = softmax over the four answer-letter logits (same readout as C2), no generation.

Zero-shot predictions do not depend on any training data, so each train+dev instance is predicted once (in chunks, resume-safe)
and `finalize_zero_shot` scores the same predictions on every seed's grouped folds and on official dev, writing the usual
jobs/<arm>/t<t>_s<s>_f<f>.json + oof/<arm>/track<t>/s<s>_f<f>.csv layout so every C1/C2 analysis tool reads it.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

from .. import data, harness
from ..c2_llm_lora.prompt import CLASSES
from ..evalutil import grouped_folds, merged_reference, score

MIN_ANSWER_MASS = 0.5  # hardening brief rule 6: full-vocabulary probability on the valid answer tokens at the answer position
MASS_ROWS = 16


def mass_ok(mass) -> bool:
    return mass is not None and mass >= MIN_ANSWER_MASS


def pick_exemplars(train_rows: list[dict], k: int, seed: int) -> list[tuple[str, str, str]]:
    """k exemplars (text1, text2, label) from TRAINING rows: labels round-robin over CLASSES, distinct pair_ids, fixed order by rng."""
    if k <= 0:
        return []
    rng = random.Random(seed)
    by = {c: sorted((r for r in train_rows if r["label"] == c), key=lambda r: r["instance_id"]) for c in CLASSES}
    out, used = [], set()
    i = 0
    while len(out) < k and any(by.values()):
        c = CLASSES[i % len(CLASSES)]; i += 1
        pool = [r for r in by[c] if r["pair_id"] not in used]
        if not pool:
            continue
        r = rng.choice(pool)
        used.add(r["pair_id"])
        out.append((r["text1"], r["text2"], r["label"]))
    rng.shuffle(out)
    return out


def all_rows(root: Path, t: int) -> tuple[list[dict], list[dict]]:
    return data.read_rows(data.split_path(root, "train", t)), data.read_rows(data.split_path(root, "dev", t))


def zs_chunks(n_rows: int, chunk: int) -> list[tuple[int, int]]:
    return [(i, min(n_rows, i + chunk)) for i in range(0, n_rows, chunk)]


def write_proba(path: Path, rows, proba) -> None:
    from ..c1.run import write_oof
    write_oof(path, rows, proba)


def read_proba(path: Path) -> dict[str, list[float]]:
    with path.open(encoding="utf-8") as fh:
        return {r["instance_id"]: [float(r[f"p_{c}"]) for c in CLASSES] for r in csv.DictReader(fh)}


def job_list(st: dict, root: Path) -> list[tuple]:
    """Zero-shot: (t, 'chunk', a, b); few-shot: (t, seed, fold|'dev') seed-major, Mixed (track 4) last."""
    jobs = []
    if st["k"] == 0:
        for t in st["tracks"]:
            tr, dv = all_rows(root, t)
            jobs += [(t, "chunk", a, b) for a, b in zs_chunks(len(tr) + len(dv), st.get("chunk", 1000))]
        return jobs
    fl = list(range(5)) + ["dev"]
    for s in st["seeds"]:
        jobs += [(t, s, f) for t in st["tracks"] if t != 4 for f in fl]
    if 4 in st["tracks"]:
        jobs += [(4, s, f) for s in st["mixed_seeds"] for f in fl]
    return jobs


def run(st: dict, cfg: dict, root: Path, out: Path, shard: str = "0/1", smoke: bool = False, engine_factory=None) -> int:
    arm = st["arm_id"]
    out.mkdir(parents=True, exist_ok=True)
    if engine_factory is None:
        from ..c2_llm_lora.engine import LoraEngine
        engine_factory = LoraEngine
    if smoke:
        eng = engine_factory(cfg)
        tr = data.read_rows(data.split_path(root, "train", 1))
        eng.set_exemplars(pick_exemplars(tr, st["k"], 1))
        longest = sorted(tr, key=lambda r: -(len(r["text1"]) + len(r["text2"])))[:16]  # real max length, real eval batch
        p = eng.proba(longest)
        mass = eng.answer_mass(tr[:MASS_ROWS])
        keep = set(sorted({r["pair_id"] for r in tr})[:32])
        closed = [r for r in tr if r["pair_id"] in keep]  # closed pair groups: the scorer needs both directions
        p64 = eng.proba(closed)
        pred_classes = sorted({CLASSES[int(x.argmax())] for x in p64})
        gold = merged_reference(root, 1, Path(tempfile.mkdtemp(prefix="dico_icl_smoke_")) / "ref_t1.csv")
        sc = score(root, gold, {r["instance_id"]: CLASSES[int(x.argmax())] for r, x in zip(closed, p64)}, {r["instance_id"] for r in closed})
        print("ICL SMOKE official scorer on closed pair groups:", sc, flush=True)
        ok = (p.shape == (16, 4) and bool((abs(p.sum(1) - 1) < 1e-3).all()) and bool(__import__("numpy").isfinite(p).all())
              and mass_ok(mass))
        (out / "smoke_ok.txt").write_text(json.dumps(dict(ok=ok, template=eng.template_mode, prefix_chars=len(eng.prefix), answer_mass=mass,
                                                          prefill=eng.prefill, pred_classes_64=pred_classes)) + "\n")
        print(f"ICL SMOKE {'PASS' if ok else 'FAIL'} {st['arm_id']} template={eng.template_mode} answer_mass={mass} classes={pred_classes}", flush=True)
        return 0 if ok else 5
    si, sn = (int(x) for x in shard.split("/"))
    jobs = job_list(st, root)[si::sn]
    budget = harness.Budget(harness.env_hard_stop(), st.get("prior_sec_per_row", 0.0))
    eng, cache, failed = None, {}, 0
    folds = 5
    scratch = Path(tempfile.mkdtemp(prefix="dico_icl_"))  # reference copies stay OUT of the work dir (no task data in result zips)
    for job in jobs:
        t = job[0]
        if t not in cache:
            cache[t] = all_rows(root, t)
        tr, dv = cache[t]
        if job[1] == "chunk":
            a, b = job[2], job[3]
            path = out / "chunks" / arm / f"track{t}" / f"rows_{a:06d}_{b:06d}.csv"
            if path.exists():
                continue
            test, ex, tag = (tr + dv)[a:b], [], f"{arm} t{t} rows {a}-{b}"
        else:
            s, f = job[1], job[2]
            path = out / "oof" / arm / f"track{t}" / f"s{s}_f{f}.csv"
            jpath = out / "jobs" / arm / f"t{t}_s{s}_f{f}.json"
            if jpath.exists():
                continue
            if f == "dev":
                train, test = tr, dv
            else:
                allr = tr + dv
                held = grouped_folds([r["pair_id"] for r in allr], folds, s)[f]
                test = [r for r in allr if r["pair_id"] in held]
                train = [r for r in allr if r["pair_id"] not in held]
                assert not ({r["pair_id"] for r in train} & {r["pair_id"] for r in test})
            ex, tag = pick_exemplars(train, st["k"], s * 100 + (0 if f == "dev" else f)), f"{arm} t{t} s{s} f{f}"
        if not budget.can_start(len(test)):
            print(f"DEADLINE: not starting {tag}", flush=True)
            (out / "STOPPED_AT_DEADLINE.txt").write_text("stopped before finishing all jobs; re-run to resume\n")
            break
        budget.heartbeat(f"start {tag} n={len(test)}")
        t0 = time.time()
        try:
            if eng is None:
                eng = engine_factory(cfg)
            eng.set_exemplars(ex)
            mass = eng.answer_mass(test[:MASS_ROWS])
            if not mass_ok(mass):  # fail fast: an invalid readout is not a result
                raise ValueError(f"answer-token mass {mass} < {MIN_ANSWER_MASS}: readout invalid")
            proba = eng.proba(test)
            if not bool(__import__("numpy").isfinite(proba).all()):
                raise FloatingPointError("non-finite probabilities")
            write_proba(path, test, proba)
            if job[1] == "chunk":
                path.with_suffix(".json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1), n=len(test), template=eng.template_mode, answer_mass=mass)))
            else:
                gold = data.split_path(root, "dev", t, "reference") if f == "dev" else merged_reference(root, t, scratch / f"ref_t{t}.csv")
                pred = {r["instance_id"]: CLASSES[int(p.argmax())] for r, p in zip(test, proba)}
                sc = score(root, gold, pred, None if f == "dev" else {r["instance_id"] for r in test})
                rec = dict(arm=arm, track=t, seed=s, fold=f, n=len(test), seconds=round(time.time() - t0, 1), scores=sc, smoke=False,
                           model=cfg["model"], k=st["k"], exemplar_labels=[e[2] for e in ex],
                           exemplar_sha1=hashlib.sha1(json.dumps(ex, ensure_ascii=False).encode()).hexdigest()[:12], template=eng.template_mode, answer_mass=mass)
                jpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = jpath.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, ensure_ascii=False)); tmp.replace(jpath)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {tag}: {e!r}", flush=True)
            failed += 1
        budget.record(time.time() - t0, len(test))
        budget.heartbeat(f"end {tag} {time.time() - t0:.0f}s")
        harness.snapshot_from_env()
    return 1 if failed else 0


def finalize_zero_shot(st: dict, root: Path, out: Path, seeds=None, mixed_seeds=None, folds: int = 5) -> dict:
    """Assemble zero-shot chunks per track and score them on each seed's grouped folds + official dev. Returns completeness info."""
    arm, info = st["arm_id"], {}
    seeds, mixed_seeds = seeds or st["seeds"], mixed_seeds or st["mixed_seeds"]
    for t in st["tracks"]:
        tr, dv = all_rows(root, t)
        n = len(tr) + len(dv)
        paths = [out / "chunks" / arm / f"track{t}" / f"rows_{a:06d}_{b:06d}.csv" for a, b in zs_chunks(n, st.get("chunk", 1000))]
        missing = [p.name for p in paths if not p.exists()]
        info[f"track{t}"] = dict(chunks=len(paths), missing=missing)
        if missing:
            continue
        prob: dict[str, list[float]] = {}
        for p in paths:
            prob.update(read_proba(p))
        allr = tr + dv
        gold_all = merged_reference(root, t, Path(tempfile.mkdtemp(prefix="dico_zs_")) / f"ref_t{t}.csv")
        lab = lambda i: CLASSES[max(range(4), key=lambda k: prob[i][k])]
        import numpy as np
        for s in (mixed_seeds if t == 4 else seeds):
            parts = grouped_folds([r["pair_id"] for r in allr], folds, s)
            for f in list(range(folds)) + ["dev"]:
                test = dv if f == "dev" else [r for r in allr if r["pair_id"] in parts[f]]
                gold = data.split_path(root, "dev", t, "reference") if f == "dev" else gold_all
                sc = score(root, gold, {r["instance_id"]: lab(r["instance_id"]) for r in test}, None if f == "dev" else {r["instance_id"] for r in test})
                write_proba(out / "oof" / arm / f"track{t}" / f"s{s}_f{f}.csv", test, np.array([prob[r["instance_id"]] for r in test]))
                secs = sum(json.loads(p.with_suffix(".json").read_text()).get("seconds", 0) for p in paths if p.with_suffix(".json").exists())
                share = secs * len(test) / n / (len(mixed_seeds if t == 4 else seeds))  # GPU time of these rows, spread over the seeds
                rec = dict(arm=arm, track=t, seed=s, fold=f, n=len(test), seconds=round(share, 1), scores=sc, smoke=False, k=0,
                           note="zero-shot: one prediction per instance, re-scored per partition", date=datetime.date.today().isoformat())
                j = out / "jobs" / arm / f"t{t}_s{s}_f{f}.json"
                j.parent.mkdir(parents=True, exist_ok=True); j.write_text(json.dumps(rec))
    (out / f"{arm}_zs_info.json").write_text(json.dumps(info, indent=2))
    return info
