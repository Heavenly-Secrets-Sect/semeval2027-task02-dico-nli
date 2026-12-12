"""Stage ff_fit (BEFORE the test release): train+dev LoRA fits of the LLM components, adapters pushed to the private HF repo.

One process per GPU (`--shard i/n`), one frozen base per process, a fresh adapter per (component, track, seed) job:
  1. fit on official train + dev of the track (C2/C3 config and engine unchanged; the 4% held-out TRAINING slice guard of
     c2_llm_lora.guard decides a retry; FAILED_TRAINING = the seed is not produced), fit seed = seed x 100;
  2. save the adapter (peft save_pretrained, fp32) once the retry decision is final, then predict dev with the in-memory adapter
     (batched, the C2 readout) -> dev_proba.csv;
  3. RELOAD the saved adapter from disk and predict dev again at batch 1 (the test-time path) -> dev_proba_b1.csv; label agreement
     with step 2 must be >= reload_agreement_min (else the job fails: a broken save/load would poison the test predictions);
  4. upload adapter + fit.json (sha256 of every file, versions, guard info) + both dev csvs, verify file by file; a failed upload
     fails the job. Dev is IN the training data: dev scores are a sanity check only.
Resume-safe: a job whose files are already on the HF repo is skipped. Adapters live outside $WORK (never in the result zip);
the small files are copied to $WORK/ff_fit/ for the zip. Rule 1: prediction = LoraEngine.proba on each row's own two phrases.
"""
from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

from .. import data, harness
from ..evalutil import data_hash, git_sha, score
from . import ensemble, hub, plan


def versions() -> dict:
    out = {"python": platform.python_version()}
    for m in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "huggingface_hub"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def agreement(a, b) -> tuple[float, float]:
    la = [ensemble.argmax_label(list(map(float, x))) for x in a]
    lb = [ensemble.argmax_label(list(map(float, x))) for x in b]
    agree = sum(x == y for x, y in zip(la, lb)) / max(1, len(la))
    maxdiff = max((abs(float(x) - float(y)) for p, q in zip(a, b) for x, y in zip(p, q)), default=0.0)
    return agree, maxdiff


def longest_pairs(rows: list[dict], n_groups: int) -> list[dict]:
    """Smoke dev subset: the n_groups longest pair_id groups that hold both directions (whole groups, so the official scorer
    finds every reverse partner of the subset)."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["pair_id"], []).append(r)
    two = [g for g in groups.values() if len(g) == 2]
    two.sort(key=lambda g: -max(len(r["text1"]) + len(r["text2"]) for r in g))
    return [r for g in two[:n_groups] for r in g]


def run_job(engine_box: dict, cfg: dict, lcfg: dict, name: str, t: int, s: int, root: Path, work: Path, store: Path,
            smoke: bool, hf_path: str, budget: harness.Budget | None = None) -> dict:
    """One fit. Raises on any failure (caller counts it)."""
    from ..c2_llm_lora.guard import Guarded
    from ..c3.llm import longest_rows
    train = data.read_rows(data.split_path(root, "train", t)) + data.read_rows(data.split_path(root, "dev", t))
    dev = data.read_rows(data.split_path(root, "dev", t))
    if smoke:
        dev = longest_pairs(dev, 8)
    fseed = plan.fit_seed(s)
    adir = store / "adapters" / name / f"track{t}" / f"s{s}"
    if adir.exists():
        shutil.rmtree(adir)
    if engine_box.get("fitter") is None:
        from ..c2_llm_lora.engine import LoraEngine
        engine_box["fitter"] = Guarded(lambda c: LoraEngine(c), holdout_frac=lcfg["holdout_frac"], floor=lcfg["holdout_floor_wf1"])
    fitter = engine_box["fitter"]
    saved: dict = {}

    def on_final(engine, info):
        saved["files"] = engine.save_adapter(adir)
        saved["info"] = dict(info)
    fitter.on_final = on_final
    t0 = time.time()
    call = longest_rows(fitter) if smoke else fitter  # smoke: 2 train steps in TRAIN mode on the 64 longest rows, real micro-batch
    p_mem = call(train, dev, lcfg, "plain", 0.0, fseed, "cuda", max_steps=2 if smoke else None)
    fitter.on_final = None
    if "files" not in saved:
        raise RuntimeError("adapter was not saved")
    eng = fitter.engine
    n_lora = eng.load_adapter(adir)
    p_b1 = eng.proba(dev, bs=1)
    eng.release_adapter()
    agree, maxdiff = agreement(p_mem, p_b1)
    secs = time.time() - t0
    ids = [r["instance_id"] for r in dev]
    ensemble.write_probs(adir / "dev_proba.csv", ids, p_mem)
    ensemble.write_probs(adir / "dev_proba_b1.csv", ids, p_b1)
    ref = data.split_path(root, "dev", t, "reference")
    sc = {}
    for tag, p in (("batched_in_memory", p_mem), ("reloaded_batch1", p_b1)):
        pred = {i: ensemble.argmax_label(list(map(float, x))) for i, x in zip(ids, p)}
        sc[tag] = {k: round(v, 4) for k, v in score(root, ref, pred, set(ids)).items()}
    rec = dict(component=name, track=t, seed=s, fit_seed=fseed, model=lcfg["model"], quant=lcfg["quant"], smoke=smoke,
               n_train=len(train), n_dev=len(dev), seconds=round(secs, 1), commit=git_sha(), data_hash=data_hash(root),
               config={k: lcfg[k] for k in sorted(lcfg) if k not in ("seeds",)}, guard=saved["info"], adapter_files=saved["files"],
               n_lora_tensors=n_lora, reload_agreement=round(agree, 5), reload_max_abs_prob_diff=round(maxdiff, 6),
               dev_scores_in_training_data=sc, versions=versions(), hf_path=hf_path,
               sha256={f: hub.sha256(adir / f) for f in plan.ADAPTER_FILES + ("dev_proba.csv", "dev_proba_b1.csv")})
    (adir / "fit.json").write_text(json.dumps(rec, indent=2))
    small = work / "ff_fit" / ("smoke" if smoke else "") / name / f"track{t}" / f"s{s}"
    small.mkdir(parents=True, exist_ok=True)
    for f in ("fit.json", "dev_proba.csv", "dev_proba_b1.csv", "adapter_config.json"):
        shutil.copy2(adir / f, small / f)
    # a 2-step smoke adapter is near-uniform (argmax ties flip on padding noise): the smoke judges the probabilities instead
    if agree < cfg["reload_agreement_min"] and not (smoke and maxdiff < 0.05):
        raise RuntimeError(f"RELOAD CHECK FAILED {name} t{t} s{s}: agreement {agree:.4f} < {cfg['reload_agreement_min']} (maxdiff {maxdiff:.3g})")
    missing = [f for f in plan.ADAPTER_FILES if f not in saved["files"]]
    if missing:
        raise RuntimeError(f"adapter files missing after save: {missing} (have {saved['files']})")
    hub.upload_dir(adir, cfg["hf_repo"], hf_path, list(plan.FIT_FILES), f"ff_fit {name} track{t} s{s} ({git_sha()})")
    if budget is not None:
        budget.record(secs, len(train))
    print(f"FF_FIT {'SMOKE ' if smoke else ''}DONE {name} t{t} s{s} {secs:.0f}s reload_agree={agree:.4f} maxdiff={maxdiff:.2e} "
          f"dev(in-train) {sc['reloaded_batch1']}", flush=True)
    return rec


def run(cfg: dict, session: int, root: Path, work: Path, store: Path, shard: str = "0/1", smoke: bool = False) -> int:
    import torch
    if not torch.cuda.is_available():
        print("ff_fit needs a GPU (nf4)", flush=True)
        return 2
    jobs = plan.fit_jobs(cfg, session)
    name = jobs[0][0]
    lcfg = plan.llm_cfg(cfg, name)
    box: dict = {}
    if smoke:  # the real job path end to end on the first job (tiny fit), uploaded under _smoke/ and removed again
        _, t, s = jobs[0]
        tag = f"ff_fit_s{session}"
        hub.smoke_roundtrip(cfg["hf_repo"], tag, store)
        path = f"_smoke/{tag}/{name}/track{t}/s{s}"
        try:
            run_job(box, cfg, lcfg, name, t, s, root, work, store, True, path)
        finally:
            hub.delete_path(cfg["hf_repo"], f"_smoke/{tag}")
        print(f"FF_FIT SELF-SMOKE PASS {name} t{t} s{s}", flush=True)
        return 0
    si, sn = (int(x) for x in shard.split("/"))
    budget = harness.Budget(harness.env_hard_stop(), lcfg.get("prior_sec_per_row", 0.0))
    failed, stopped = 0, False
    for (n, t, s) in jobs[si::sn]:
        path = plan.hf_dir(cfg, n, t, s)
        if hub.has_files(cfg["hf_repo"], path, list(plan.FIT_FILES)):
            print(f"FF_FIT SKIP {n} t{t} s{s}: already on {cfg['hf_repo']}/{path}", flush=True)
            continue
        n_train = len(data.read_rows(data.split_path(root, "train", t))) + len(data.read_rows(data.split_path(root, "dev", t)))
        if not budget.can_start(n_train):
            print(f"DEADLINE: not starting {n} t{t} s{s} (estimate {budget.estimate(n_train) / 60:.0f} min)", flush=True)
            stopped = True
            break
        budget.heartbeat(f"start ff_fit {n} t{t} s{s} n_train={n_train}")
        t0 = time.time()
        try:
            run_job(box, cfg, lcfg, n, t, s, root, work, store, False, path, budget)
        except Exception as e:  # noqa: BLE001  (keep the other seeds going; non-zero exit at the end)
            failed += 1
            print(f"FAILED ff_fit {n} t{t} s{s}: {type(e).__name__}: {e}", flush=True)
            budget.record(time.time() - t0, n_train)
            try:
                if box.get("fitter") is not None and box["fitter"].engine is not None:
                    box["fitter"].engine.release_adapter()
            except Exception:  # noqa: BLE001
                pass
        budget.heartbeat(f"end ff_fit {n} t{t} s{s}")
        harness.snapshot_from_env()
    if stopped:
        (work / "ff_fit").mkdir(parents=True, exist_ok=True)
        (work / "ff_fit" / "STOPPED_AT_DEADLINE.txt").write_text("stopped before finishing all jobs; re-release to resume\n")
    return 1 if failed else 0


def summary(cfg: dict, session: int, work: Path) -> int:
    """After both workers: every job of the session must be on the HF repo (uploaded now or earlier). Non-zero otherwise."""
    files = set(hub.list_files(cfg["hf_repo"]))
    rows, missing = [], []
    for (n, t, s) in plan.fit_jobs(cfg, session):
        path = plan.hf_dir(cfg, n, t, s)
        ok = all(f"{path}/{f}" in files for f in plan.FIT_FILES)
        rec_p = work / "ff_fit" / n / f"track{t}" / f"s{s}" / "fit.json"
        rec = json.loads(rec_p.read_text()) if rec_p.exists() else {}
        rows.append(dict(component=n, track=t, seed=s, on_hf=ok, this_session=bool(rec), seconds=rec.get("seconds"),
                         reload_agreement=rec.get("reload_agreement"), retried=rec.get("guard", {}).get("retried"),
                         val_wf1=rec.get("guard", {}).get("val", {}).get("val_wf1"),
                         dev_in_train=rec.get("dev_scores_in_training_data", {}).get("reloaded_batch1")))
        if not ok:
            missing.append(f"{n}/track{t}/s{s}")
    res = dict(session=session, repo=cfg["hf_repo"], jobs=rows, missing=missing, all_on_hf=not missing,
               gpu_hours=round(sum(r["seconds"] or 0 for r in rows) / 3600, 3))
    (work / "ff_fit").mkdir(parents=True, exist_ok=True)
    (work / "ff_fit" / f"summary_s{session}.json").write_text(json.dumps(res, indent=2))
    print("FF_FIT SUMMARY", json.dumps({k: v for k, v in res.items() if k != "jobs"}), flush=True)
    return 0 if not missing else 1
