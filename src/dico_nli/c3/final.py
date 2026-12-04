"""Rule-1-safe test pipeline (submission path) and its dry run on the official dev set.

Test files have opaque ids and no pair_id. The submission path therefore:
  - reads only instance_id, text1, text2 (+ text1_lang/text2_lang) from the test file (`read_test_rows`), never pair_id,
    reverse_pair_id, label, row order or any file property;
  - predicts ONE instance per forward pass (batch 1: not even padding couples two instances), in fp32 (autocast off; c3-r1
    showed fp16 batched vs batch-1 flipping 6/660 labels, so both dry-run paths and the submission path are fp32);
  - writes `instance_id,label` in the file's own order (writing order is irrelevant to every prediction).
Training (train or train+dev) may use pair links (c1.units). The plain head only: the anti arm is refused here.

Dry run (`dry_run_track`): train on official train with the C1 config (plain, lambda 0, fit seed 42*100 like the C1b dev job),
then predict dev twice: (a) the usual batched path on the original rows; (b) the submission path on a BLIND copy of dev
(pair_id/label/reverse dropped, opaque random ids, shuffled rows), batch 1. (b) is mapped back to the original ids, validated
with the organizers' reader/validator and scored; agreement with (a) must be ~1.0 (padding numerics only).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from pathlib import Path

from .. import data, harness
from ..evalutil import score

CLASSES_ = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]  # = c1.model.CLASSES (no torch import here)
TEST_FIELDS = ("instance_id", "text1", "text2", "text1_lang", "text2_lang")
FORBIDDEN_FIELDS = ("pair_id", "reverse_pair_id", "label")


def read_test_rows(path: Path) -> list[dict]:
    """Rows of a test file restricted to TEST_FIELDS (whatever else the file holds is never read into the predictor)."""
    out = []
    for r in data.read_rows(Path(path)):
        out.append({k: r.get(k, "") for k in TEST_FIELDS})
    return out


def make_blind(rows: list[dict], seed: int) -> tuple[list[dict], dict[str, str]]:
    """Simulated test file from labelled rows: opaque ids, shuffled order, only TEST_FIELDS. Returns (blind rows, opaque -> original)."""
    rng = random.Random(seed)
    salt = f"{rng.random():.17f}"
    blind, back = [], {}
    for r in rows:
        oid = "t_" + hashlib.sha1((salt + r["instance_id"]).encode()).hexdigest()[:16]
        back[oid] = r["instance_id"]
        blind.append(dict({k: r.get(k, "") for k in TEST_FIELDS}, instance_id=oid))
    rng.shuffle(blind)
    return blind, back


def predict_test(predict_one, rows: list[dict]) -> list[list[float]]:
    """One call per instance; `predict_one(text1, text2)` sees nothing but the instance's own two phrases."""
    return [list(predict_one(r["text1"], r["text2"])) for r in rows]


def write_submission(path: Path, ids: list[str], labels: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id", "label"])
        w.writerows(zip(ids, labels))
    tmp.replace(path)
    return path


def validate_submission(root: Path, sub: Path, reference: Path) -> int:
    """Organizers' reader + validator (one prediction per reference id, no duplicates/unknown ids, valid labels)."""
    data.use_official_scorer(root)
    from evaluation_functions.io import read_prediction_file, read_reference_file
    from evaluation_functions.validation import validate_prediction_records
    gold = {g.instance_id: g for g in read_reference_file(reference)}
    return len(validate_prediction_records(read_prediction_file(sub), gold))


DESCRIPTION = """DRAFT description.txt (fill in team name and final numbers before submission)
System: mDeBERTa-v3-base (microsoft/mdeberta-v3-base) fine-tuned as a 4-way classifier over the ordered phrase pair
"[CLS] text1 [SEP] text2"; one model per track; {seeds} seeds, probabilities averaged per instance.
Training data: DiCo-NLI final_data train + dev of the same track only (no PhrasIS, no other external data); training-only swap
augmentation (each training pair is also shown in the reversed order with the reversed label).
Hyper-parameters: lr 2e-5, 4 epochs, batch 16 pairs, max length 64, warmup 10%, weight decay 0.01, fp16 autocast in training.
Prediction: fp32; every instance is predicted independently from its own two phrases, one instance per forward pass. No instance id,
pair id, row order, file property, reversed counterpart, or prediction of another track is used (Codabench rule 1).
Code: available on request.
"""


def fp32(cfg: dict) -> dict:
    """Prediction config of the submission path: autocast off (fp32 compute; training keeps its own setting)."""
    return dict(cfg, autocast=False)


def dry_run_track(t: int, root: Path, out: Path, cfg: dict, seed: int, device: str, budget: harness.Budget | None = None) -> dict | None:
    """One track of the dry run (resume-safe: skipped if check.json exists)."""
    from ..c1 import run as c1run
    from ..c1.model import CLASSES
    d = out / f"track{t}"
    if (d / "check.json").exists():
        return json.loads((d / "check.json").read_text())
    train = data.read_rows(data.split_path(root, "train", t))
    dev = data.read_rows(data.split_path(root, "dev", t))
    if budget is not None:
        if not budget.can_start(len(train)):
            print(f"DEADLINE: not starting final_dry track{t}", flush=True)
            return None
        budget.heartbeat(f"start final_dry t{t} n_train={len(train)}")
    t0 = time.time()
    fit_seed = seed * 100  # = the C1/C1b official-dev job seed for this training seed
    model, tok = c1run.train_model(train, cfg, "plain", 0.0, fit_seed, device)
    pcfg = fp32(cfg)
    batched = c1run.predict_proba(model, tok, dev, pcfg, device)                     # (a) usual path, original rows (fp32)
    blind, back = make_blind(dev, seed=fit_seed + t)
    single = predict_test(lambda a, b: c1run.predict_proba(model, tok, [{"text1": a, "text2": b}], pcfg, device, batch=1)[0], blind)  # (b)
    c1run.free(model, device)
    secs = time.time() - t0
    pa = {r["instance_id"]: p for r, p in zip(dev, batched)}
    pb = {back[r["instance_id"]]: p for r, p in zip(blind, single)}
    lab = lambda p: CLASSES[max(range(len(CLASSES)), key=lambda i: p[i])]
    agree = sum(lab(pa[i]) == lab(pb[i]) for i in pa) / len(pa)
    maxdiff = max(abs(float(x) - float(y)) for i in pa for x, y in zip(pa[i], pb[i]))
    c1run.write_oof(d / "batched_fdev.csv", dev, batched)
    sub_blind = write_submission(d / "submission_blind_ids.csv", [r["instance_id"] for r in blind], [lab(p) for p in single])
    sub = write_submission(d / "submission.csv", [back[r["instance_id"]] for r in blind], [lab(p) for p in single])
    ref = data.split_path(root, "dev", t, "reference")
    n_valid = validate_submission(root, sub, ref)
    rec = dict(track=t, seed=seed, fit_seed=fit_seed, n=len(dev), seconds=round(secs, 1), agreement=round(agree, 5), max_abs_prob_diff=round(maxdiff, 6),
               n_validated=n_valid, scores_batched=score(root, ref, {i: lab(p) for i, p in pa.items()}),
               scores_blind_single=score(root, ref, {i: lab(p) for i, p in pb.items()}), sub_blind_rows=sum(1 for _ in sub_blind.open()) - 1,
               model=cfg["model"], predict_dtype="fp32", ok=bool(agree >= 0.995 and n_valid == len(dev)))
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "check.tmp"; tmp.write_text(json.dumps(rec, indent=2)); tmp.replace(d / "check.json")
    if budget is not None:
        budget.record(secs, len(train))
        budget.heartbeat(f"end final_dry t{t} agreement={agree:.4f} maxdiff={maxdiff:.2e}")
    harness.snapshot_from_env()
    print("FINAL_DRY", json.dumps(rec), flush=True)
    return rec


def run(st: dict, cfg: dict, root: Path, out: Path, shard: str = "0/1", smoke: bool = False) -> int:
    import torch
    if cfg.get("arm", "plain") != "plain":
        print("the submission path is the plain head only", flush=True)
        return 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("no GPU: refusing to run", flush=True)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "description_draft.txt").write_text(DESCRIPTION.format(seeds=5))
    if smoke:  # 2 steps on track 1, 30 dev rows through both paths
        from ..c1 import run as c1run
        train = data.read_rows(data.split_path(root, "train", 1))[:200]
        dev = data.read_rows(data.split_path(root, "dev", 1))[:30]
        model, tok = c1run.train_model(train, cfg, "plain", 0.0, 1, device, max_steps=2)
        blind, back = make_blind(dev, 1)
        p = predict_test(lambda a, b: c1run.predict_proba(model, tok, [{"text1": a, "text2": b}], fp32(cfg), device, batch=1)[0], blind)
        pb = c1run.predict_proba(model, tok, [{"text1": r["text1"], "text2": r["text2"]} for r in blind], fp32(cfg), device)
        c1run.free(model, device)
        maxdiff = max(abs(float(x) - float(y)) for a_, b_ in zip(p, pb) for x, y in zip(a_, b_))
        # rule-1 / determinism check: fp32 batch-1 equals fp32 batched (padding must not couple instances)
        ok = (len(p) == len(dev) and all(abs(sum(x) - 1) < 1e-3 for x in p) and set(back.values()) == {r["instance_id"] for r in dev}
              and maxdiff < 1e-3)
        sub = write_submission(out / "smoke_submission.csv", [back[r["instance_id"]] for r in blind],
                               [CLASSES_[max(range(4), key=lambda i: x[i])] for x in p])
        print(f"FINAL_DRY SMOKE {'PASS' if ok else 'FAIL'} fp32 batch1-vs-batched maxdiff={maxdiff:.2e} rows={len(p)} sub={sub.name}", flush=True)
        (out / "smoke_ok.txt").write_text(json.dumps(dict(ok=ok, maxdiff=maxdiff)) + "\n")
        return 0 if ok else 5
    si, sn = (int(x) for x in shard.split("/"))
    budget = harness.Budget(harness.env_hard_stop(), st.get("prior_sec_per_row", 0.0))
    bad = 0
    for t in st["tracks"][si::sn]:
        rec = dry_run_track(t, root, out, cfg, st["seed"], device, budget)
        if rec is None:
            (out / "STOPPED_AT_DEADLINE.txt").write_text("stopped\n")
            break
        bad += not rec["ok"]
    return 1 if bad else 0
