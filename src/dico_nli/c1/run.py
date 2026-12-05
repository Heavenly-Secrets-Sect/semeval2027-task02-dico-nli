"""C1 driver: mDeBERTa arms on grouped CV (train+dev, 5 folds x seeds) plus the official-dev check.

    python -m dico_nli.c1.run --out results/c1 --arm plain          # arm B: lambda sweep, single pass
    python -m dico_nli.c1.run --out results/c1 --arm anti           # arm A: RULE-1 GRAY ZONE, pending organizer ruling
    python -m dico_nli.c1.run --out results/c1 --mode select-lambda # pick lambda on EN CV (wF1 + HardCons)
    python -m dico_nli.c1.run --out results/c1 --mode aggregate     # summary.json, runs rows, kill rule for A

Resume-safe per (arm, track, seed, fold) job: a job is done once its json exists. fp16 autocast only.
Nothing here imports dico_nli.analysis (rule 1; tests/test_rule1.py).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
import os
import random
import shutil
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import data, harness
from ..evalutil import data_hash, git_sha, grouped_folds, merged_reference, ms, score
from .units import flip, training_units

METRICS = ("weighted_f1", "hard_cons", "soft_cons")
RUN_FIELDS = "run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(",")
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "c1_encoder_mdeberta.json"


def arm_name(arm: str, lam: float | None) -> str:
    return "anti" if arm == "anti" else f"plain_l{lam:g}"


def list_jobs(arms: list[str], tracks, seeds, mixed_seeds, folds: int, dev_check: bool, order: str = "track"):
    jobs = []
    if order == "seed":  # seed-major (C1b): a cut session still holds complete seeds; Mixed (track 4) last
        fl = list(range(folds)) + (["dev"] if dev_check else [])
        for s in seeds:
            for t in tracks:
                if t != 4:
                    jobs += [(t, s, f, a) for a in arms for f in fl]
        if 4 in tracks:
            jobs += [(4, s, f, a) for s in mixed_seeds for a in arms for f in fl]
        return jobs
    for t in tracks:
        for s in (mixed_seeds if t == 4 else seeds):
            for a in arms:
                for f in list(range(folds)) + (["dev"] if dev_check else []):
                    jobs.append((t, s, f, a))
    return jobs


def select_jobs(jobs: list, only) -> list:
    """Keep only the jobs named in `only` ("t<track>_s<seed>_f<fold>", e.g. a targeted rerun of a few folds); None/empty = all."""
    if not only:
        return jobs
    keep = set(only)
    return [j for j in jobs if f"t{j[0]}_s{j[1]}_f{j[2]}" in keep]


def job_paths(out: Path, a: str, t: int, s: int, f) -> tuple[Path, Path]:
    return out / "jobs" / a / f"t{t}_s{s}_f{f}.json", out / "oof" / a / f"track{t}" / f"s{s}_f{f}.csv"


# ---------------------------------------------------------------- training (needs torch)
_BASE: dict[str, object] = {}


def _torch():
    import torch
    return torch


def build_model(arm: str, cfg: dict, encoder=None, hidden: int | None = None):
    from .model import AntiClassifier, PlainClassifier
    if encoder is None:
        from transformers import AutoModel
        if cfg["model"] not in _BASE:
            _BASE[cfg["model"]] = AutoModel.from_pretrained(cfg["model"])
        encoder = copy.deepcopy(_BASE[cfg["model"]])
    hidden = hidden or encoder.config.hidden_size
    if cfg.get("grad_ckpt") and hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    if cfg.get("freeze_embeddings") and hasattr(encoder, "get_input_embeddings"):
        for p in encoder.get_input_embeddings().parameters():
            p.requires_grad_(False)
    m = (AntiClassifier if arm == "anti" else PlainClassifier)(encoder, hidden)
    m.pool = cfg.get("pool", "cls")
    return m


LAST_TRAIN: dict = {}  # training-loss stats of the last train_model call (label-free w.r.t. the evaluated rows)


def train_model(train_rows, cfg: dict, arm: str, lam: float, seed: int, device: str, max_steps: int | None = None, tok=None,
                encoder=None, hidden=None):
    """Train on `train_rows` (pair links used here only: training units / swap augmentation). Returns (model, tok).

    cfg["swap_aug"] (default True): False = train on the rows exactly as given (no synthetic reverse view, CE on the given order
    only, 2 x batch_units rows per step so a step sees as many sequences as with swap). cfg["autocast"] (default True): False =
    full fp32 compute (the master weights are fp32 either way: from_pretrained loads fp32, the optimizer steps fp32 params).
    """
    torch = _torch()
    from .model import IDX, unit_loss
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = build_model(arm, cfg, encoder, hidden).to(device)
    use_fp16 = device.startswith("cuda") and cfg.get("autocast", True)
    swap = cfg.get("swap_aug", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": cfg["lr"]},
                             {"params": head, "lr": cfg.get("head_lr", cfg["lr"])}], weight_decay=cfg["weight_decay"])
    if swap:
        units, bs = training_units(train_rows), cfg["batch_units"]
    else:
        if arm != "plain":
            raise ValueError("swap_aug=False is defined for the plain head only")
        units, bs = [(r["text1"], r["text2"], r["label"]) for r in train_rows], 2 * cfg["batch_units"]
    per_epoch = math.ceil(len(units) / bs)
    total = max_steps or cfg["epochs"] * per_epoch
    warm = max(1, int(cfg["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / total))

    def enc(a, b):
        return {k: v.to(device) for k, v in tok(a, b, padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt").items()}

    rng = random.Random(seed)
    model.train(); step = 0; losses = []
    while step < total:
        order = list(range(len(units))); rng.shuffle(order)
        for i in range(0, len(order), bs):
            if step >= total:
                break
            if swap:
                batch = [units[j] if rng.random() < 0.5 else flip(units[j]) for j in order[i:i + bs]]  # random orientation
            else:
                batch = [units[j] for j in order[i:i + bs]]
            a, b, y = zip(*batch)
            yt = torch.tensor([IDX[v] for v in y], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                if swap:
                    loss, _ = unit_loss(model, enc(list(a) + list(b), list(b) + list(a)), len(batch), yt, lam)
                else:
                    loss = torch.nn.functional.cross_entropy(model.logits(enc(list(a), list(b))).float(), yt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            step += 1
    k = max(1, len(losses) // 5)
    LAST_TRAIN.clear()
    LAST_TRAIN.update(steps=step, loss_first=round(float(np.mean(losses[:k])), 4) if losses else None,
                      loss_last=round(float(np.mean(losses[-k:])), 4) if losses else None,
                      loss_finite=bool(all(math.isfinite(x) for x in losses)), autocast=bool(use_fp16), swap_aug=bool(swap))
    del opt
    model.eval()
    return model, tok


def predict_proba(model, tok, rows, cfg: dict, device: str, batch: int = 128) -> np.ndarray:
    """P(label | instance) for each row, from the row's own text1/text2 only (anti: both orders of the same two phrases)."""
    torch = _torch()
    from .model import CLASSES
    use_fp16 = device.startswith("cuda") and cfg.get("autocast", True)
    model.eval()

    def enc(a, b):
        return {k: v.to(device) for k, v in tok(a, b, padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt").items()}

    q1, q2 = [r["text1"] for r in rows], [r["text2"] for r in rows]
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
        for i in range(0, len(q1), batch):
            ab = enc(q1[i:i + batch], q2[i:i + batch])
            ba = enc(q2[i:i + batch], q1[i:i + batch]) if model.reverses_internally else None
            out.append(torch.softmax(model.logits(ab, ba).float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def free(model, device: str) -> None:
    del model
    if device.startswith("cuda"):
        _torch().cuda.empty_cache()


def fit_predict(train_rows, test_rows, cfg: dict, arm: str, lam: float, seed: int, device: str,
                max_steps: int | None = None, tok=None, encoder=None, hidden=None) -> np.ndarray:
    """Train on `train_rows`, return P(label | instance) for each of `test_rows` (rows are scored independently)."""
    model, tok = train_model(train_rows, cfg, arm, lam, seed, device, max_steps, tok, encoder, hidden)
    out = predict_proba(model, tok, test_rows, cfg, device)
    free(model, device)
    return out


def write_oof(path: Path, rows, proba: np.ndarray):
    from .model import CLASSES
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id", "label"] + [f"p_{c}" for c in CLASSES])
        for r, p in zip(rows, proba):
            w.writerow([r["instance_id"], CLASSES[int(p.argmax())]] + [f"{x:.5f}" for x in p])
    tmp.replace(path)


def run_jobs(a, cfg: dict, fitter=None) -> int:
    """`a.order` ("track"|"seed") and `a.deadline` (epoch seconds; stop STARTING jobs that would not finish) are optional (C1b)."""
    torch = _torch()
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not a.allow_cpu:
        print("no GPU: refusing to run on CPU (use --allow-cpu for the local smoke run only)", file=sys.stderr)
        return 2
    fitter = fitter or fit_predict
    label = getattr(a, "arm_label", None)  # set by the C2 driver (single arm, no lambda)
    lams = [float(x) for x in a.lambdas] if a.arm == "plain" else [None]
    arms = [(label, 0.0)] if label else [(arm_name(a.arm, lam), lam) for lam in lams]
    seeds = a.seeds or cfg["seeds"]
    mixed = a.mixed_seeds or cfg["mixed_seeds"]
    folds = a.folds or cfg["folds"]
    dev_check = not a.no_dev_check
    if a.smoke:
        a.tracks, seeds, mixed, folds, dev_check = [a.tracks[0]], seeds[:1], mixed[:1], 1, False  # the step's own first track
    jobs = list_jobs([n for n, _ in arms], a.tracks, seeds, mixed, folds, dev_check, getattr(a, "order", "track"))
    if not a.smoke:
        jobs = select_jobs(jobs, getattr(a, "only", None))  # c3-r4: targeted fold reruns (the smoke always runs its own first job)
    si, sn = (int(x) for x in a.shard.split("/"))
    jobs = jobs[si::sn]
    lam_of = dict(arms)
    scratch = Path(tempfile.mkdtemp(prefix="dico_c1_"))
    sha, dh, today = git_sha(), data_hash(a.root), datetime.date.today().isoformat()
    cache: dict = {}
    failed = 0
    deadline = getattr(a, "deadline", None) or harness.env_hard_stop()
    # job-start guard: rate = max seconds per training row seen (failed jobs too), prior from the config before the first job
    budget = harness.Budget(deadline, cfg.get("prior_sec_per_row", 0.0))
    stopped = False
    try:
        for (t, s, f, name) in jobs:
            jpath, opath = job_paths(a.out, name, t, s, f)
            if jpath.exists():
                continue
            if t not in cache:
                tr = data.read_rows(data.split_path(a.root, "train", t)); dv = data.read_rows(data.split_path(a.root, "dev", t))
                cache[t] = (tr, dv, merged_reference(a.root, t, scratch / f"all_t{t}.csv"))
            tr, dv, gold_all = cache[t]
            t0 = time.time()
            if f == "dev":
                train, test, gold, subset = tr, dv, data.split_path(a.root, "dev", t, "reference"), None
            else:
                allrows = tr + dv
                held = grouped_folds([r["pair_id"] for r in allrows], folds if not a.smoke else cfg["folds"], s)[f]
                test = [r for r in allrows if r["pair_id"] in held]
                train = [r for r in allrows if r["pair_id"] not in held]
                gold, subset = gold_all, None
                if a.smoke:
                    keep = set(sorted(held)[:40])
                    test = [r for r in test if r["pair_id"] in keep]
                subset = {r["instance_id"] for r in test}
            assert not ({r["pair_id"] for r in train} & {r["pair_id"] for r in test}), "pair_id leaks across train/test (an instance and its reverse must share a fold)"
            if not budget.can_start(len(train)):
                print(f"DEADLINE: not starting {name} t{t} s{s} f{f} (estimate {budget.estimate(len(train)) / 60:.1f} min); "
                      "stopping with resume-safe partial results", flush=True)
                stopped = True
                break
            budget.heartbeat(f"start {name} t{t} s{s} f{f} n_train={len(train)}")
            try:
                proba = fitter(train, test, cfg, a.arm, lam_of[name] or 0.0, s * 100 + (0 if f == "dev" else f), device,
                                    max_steps=2 if a.smoke else None)
                write_oof(opath, test, proba)
                from .model import CLASSES
                pred = {r["instance_id"]: CLASSES[int(p.argmax())] for r, p in zip(test, proba)}
                sc = score(a.root, gold, pred, subset)
            except Exception as e:  # noqa: BLE001  (surface, keep other jobs going, non-zero exit at the end)
                print(f"FAILED {name} t{t} s{s} f{f}: {e!r}", file=sys.stderr, flush=True)
                failed += 1
                budget.record(time.time() - t0, len(train))
                budget.heartbeat(f"end FAILED {name} t{t} s{s} f{f}")
                harness.snapshot_from_env()
                continue
            rec = dict(arm=name, track=t, seed=s, fold=f, n=len(test), seconds=round(time.time() - t0, 1), device=device,
                       commit=sha, scores=sc, smoke=bool(a.smoke), model=cfg["model"], **getattr(fitter, "last_info", {}))
            budget.record(rec["seconds"], len(train))
            jpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = jpath.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(jpath)
            print(f"done {name} t{t} s{s} f{f} {sc} {rec['seconds']}s", flush=True)
            budget.heartbeat(f"end {name} t{t} s{s} f{f} {rec['seconds']}s")
            harness.snapshot_from_env()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if stopped:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "STOPPED_AT_DEADLINE.txt").write_text("stopped before finishing all jobs; re-run to resume\n")
    return 1 if failed else 0


# ---------------------------------------------------------------- aggregation (no torch)
def load_jobs(out: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((out / "jobs").glob("*/t*.json"))]


def aggregate(out: Path, cfg: dict, cycle: str = "C1", root: Path | None = None, prefix: str = "c1") -> dict:
    recs = load_jobs(out)
    by: dict[tuple, dict] = {}
    for r in recs:
        d = by.setdefault((r["arm"], r["track"]), {"cv": {}, "dev": {}, "seconds": {}})
        (d["dev"] if r["fold"] == "dev" else d["cv"]).setdefault(r["seed"], []).append(r["scores"])
        d["seconds"][r["seed"]] = d["seconds"].get(r["seed"], 0.0) + r["seconds"]
    summary, raw = {}, {}
    for (arm, t), d in sorted(by.items()):
        seed_means = {s: {m: st.mean(x[m] for x in v) for m in METRICS} for s, v in d["cv"].items()}
        entry = {"cv_seeds": sorted(seed_means), "cv_folds_per_seed": {str(s): len(v) for s, v in d["cv"].items()},
                 "gpu_hours": round(sum(d["seconds"].values()) / 3600, 3)}
        if seed_means:
            entry["cv"] = {m: ms([seed_means[s][m] for s in seed_means]) for m in METRICS}
            raw[(arm, t)] = {m: st.mean(seed_means[s][m] for s in seed_means) for m in METRICS}
        if d["dev"]:
            dm = {s: {m: st.mean(x[m] for x in v) for m in METRICS} for s, v in d["dev"].items()}
            entry["dev"] = {m: ms([dm[s][m] for s in dm]) for m in METRICS}
        summary[f"{arm}@track{t}"] = entry
        d["seed_means"], d["dev_means"] = seed_means, ({s: {m: st.mean(x[m] for x in v) for m in METRICS} for s, v in d["dev"].items()} if d["dev"] else {})
    summary["_kill_rule_A"] = kill_rule(raw, cfg["kill_A_hardcons_margin"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    meta = dict(date=datetime.date.today().isoformat(), commit=git_sha(), cycle=cycle,
                data_hash=data_hash(root) if root and root.exists() else "")
    rows = []
    for (arm, t), d in sorted(by.items()):
        for s, mm in sorted(d["seed_means"].items()):
            for i, m in enumerate(METRICS):
                rows.append(dict(meta, variant=f"{prefix}_{arm}@track{t}", seed=s, split="cv5_grouped_train+dev", fold="mean", metric=m,
                                 value=round(mm[m], 4), gpu_hours=round(d["seconds"].get(s, 0) / 3600, 4) if i == 0 else 0,
                                 notes=f"{cfg['model']} fp16 lr{cfg['lr']:g} {cfg['epochs']}ep; mean over folds; gpu_hours = whole seed incl. dev job on first metric row"))
        for s, mm in sorted(d["dev_means"].items()):
            for m in METRICS:
                rows.append(dict(meta, variant=f"{prefix}_{arm}@track{t}", seed=s, split="dev_official", fold="", metric=m, value=round(mm[m], 4),
                                 gpu_hours=0, notes="train -> official dev"))
    with (out / "runs_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RUN_FIELDS); w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"run_id": f"{cycle}-{i:04d}", **{k: r.get(k, "") for k in RUN_FIELDS if k != "run_id"}})
    for k, v in summary.items():
        if k.startswith("_"):
            print(k, json.dumps(v)); continue
        print(f"{k:28s} CV {v.get('cv')} | dev {v.get('dev')} | {v['gpu_hours']} GPU-h")
    return summary


def kill_rule(raw: dict, margin: float) -> dict:
    """Kill arm A if its CV HardCons beats plain mDeBERTa (plain_l0) by less than `margin` (mean over the available EN/ES/EU tracks)."""
    res = {"margin": margin, "per_track": {}}
    for t in (1, 2, 3, 4):
        if ("anti", t) in raw and ("plain_l0", t) in raw:
            res["per_track"][f"track{t}"] = round(raw[("anti", t)]["hard_cons"] - raw[("plain_l0", t)]["hard_cons"], 4)
    mono = [v for k, v in res["per_track"].items() if k != "track4"]
    res["mean_gain_EN_ES_EU"] = round(st.mean(mono), 4) if mono else None
    res["kill_A"] = None if not mono else bool(res["mean_gain_EN_ES_EU"] < margin)
    return res


def select_lambda(out: Path, track: int) -> float:
    """Pre-declared rule: argmax over lambda of mean-over-seeds(wF1 + HardCons) on CV of `track`; ties -> smaller lambda."""
    best, best_v = None, -1.0
    for d in sorted((out / "jobs").glob("plain_l*")):
        lam = float(d.name[len("plain_l"):])
        recs = [json.loads(p.read_text()) for p in d.glob(f"t{track}_s*_f[0-9].json")]
        if not recs:
            continue
        v = st.mean(r["scores"]["weighted_f1"] + r["scores"]["hard_cons"] for r in recs)
        if v > best_v + 1e-9 or (abs(v - best_v) <= 1e-9 and best is not None and lam < best):
            best, best_v = lam, v
    if best is None:
        raise SystemExit(f"no finished plain jobs for track {track}")
    (out / "best_lambda.txt").write_text(f"{best:g}\n")
    print(f"best lambda on track {track}: {best:g} (wF1+HardCons {best_v:.4f})")
    return best


def build_parser(cfg: dict, default_config: Path = DEFAULT_CONFIG):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=default_config)
    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--mode", choices=["run", "aggregate", "select-lambda"], default="run")
    ap.add_argument("--arm", choices=["plain", "anti"], default="plain",
                    help="anti = RULE-1 GRAY ZONE (internal reversal), pending organizer ruling; never the default submission path")
    ap.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/c1"))
    ap.add_argument("--tracks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--mixed-seeds", type=int, nargs="+", dest="mixed_seeds")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--lambdas", nargs="+", default=cfg["lambdas"])
    ap.add_argument("--model")
    ap.add_argument("--no-dev-check", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job (one process per GPU)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-cpu", action="store_true", help="local smoke only; Kaggle stages require a GPU")
    ap.add_argument("--smoke", action="store_true", help="2 optimizer steps, track 1, 1 seed, 1 fold, 40 held-out pairs")
    ap.add_argument("--cycle", default="C1")
    ap.add_argument("--runs-csv", type=Path, help="aggregate: also append the rows to this runs.csv")
    return ap


def load_config(argv, default_config: Path = DEFAULT_CONFIG) -> dict:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=default_config)
    known, _ = pre.parse_known_args(argv)
    return json.loads(known.config.read_text())


def main(argv=None) -> int:
    cfg = load_config(argv)
    a = build_parser(cfg).parse_args(argv)
    if a.model:
        cfg["model"] = a.model
    if a.mode == "select-lambda":
        select_lambda(a.out, cfg["lambda_select_track"]); return 0
    if a.mode == "aggregate":
        aggregate(a.out, cfg, a.cycle, a.root)
        if a.runs_csv:
            new = not a.runs_csv.exists() or a.runs_csv.stat().st_size == 0
            rows = list(csv.DictReader((a.out / "runs_rows.csv").open()))
            with a.runs_csv.open("a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
                if new:
                    w.writeheader()
                w.writerows(rows)
        return 0
    return run_jobs(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
