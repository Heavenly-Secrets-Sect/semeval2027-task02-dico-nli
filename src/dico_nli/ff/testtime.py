"""Stage ff_test (AFTER the test release; FF_TEST_SOURCE=rehearsal runs it on a blind copy of dev before that).

  prepare  test inputs (ff.testdata) -> $WORK/ff_test/test_ids/track<t>.txt + inputs.json; LLM adapters from the private HF repo,
           sha256-checked against their fit.json (a missing/corrupt seed is dropped and logged; the fallback rule decides);
  llm      per LLM component: one nf4 base per process, each adapter loaded in turn, every test row predicted at batch 1
           -> $WORK/ff_test/probs/<component>/track<t>/s<seed>.csv;
  enc      mDeBERTa plain refit on train+dev of the track (fit seed = seed x 100; training-loss guard: one fp32 retry, then
           FAILED_TRAINING = seed dropped), test rows predicted in fp32 at batch 1 (c3.final path) -> probs/mdeberta_plain/...;
  final    ff.ensemble (frozen rule + fallbacks) -> $WORK/ff_test/submission/track<t>_predictions.csv, organizers' reader +
           validator against the test ids, summary.json, description_draft.txt (contact filled in locally by ff.package final).
Rule 1: every prediction reads the instance's own text1/text2 only (c3.final.predict_test / LoraEngine.proba with bs=1).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .. import data, harness
from ..evalutil import git_sha
from . import ensemble, hub, plan, testdata


def parts() -> list[str]:
    """FF_PARTS: "llm enc" (default, GPU session) or "enc" (CPU fallback session: mDeBERTa only)."""
    return os.environ.get("FF_PARTS", "llm enc").split()


def ff_dir(work: Path) -> Path:
    return Path(work) / "ff_test"


def load_inputs(work: Path) -> dict[int, list[dict]]:
    meta = json.loads((ff_dir(work) / "inputs.json").read_text())
    return {int(t): testdata.read_input(Path(v["path"])) for t, v in meta["tracks"].items()}


# ------------------------------------------------------------------ prepare (CPU)
def prepare(cfg: dict, session: int, root: Path, work: Path, store: Path, source: str) -> int:
    sess = plan.test_session(cfg, session)
    tracks = [int(x) for x in os.environ.get("FF_TRACKS", " ".join(map(str, sess["tracks"]))).split()]
    found = testdata.fetch(source, cfg, root, store / "test_input")
    d = ff_dir(work)
    (d / "test_ids").mkdir(parents=True, exist_ok=True)
    meta = dict(source=source, commit=git_sha(), tracks={}, missing_tracks=[])
    for t in tracks:
        if t not in found:
            meta["missing_tracks"].append(t)
            print(f"TEST INPUT: no file for track {t} (it will get no prediction file)", flush=True)
            continue
        rows = testdata.read_input(found[t]["input"])
        (d / "test_ids" / f"track{t}.txt").write_text("".join(r["instance_id"] + "\n" for r in rows))
        meta["tracks"][str(t)] = dict(path=str(found[t]["input"]), file=found[t]["input"].name, rows=len(rows),
                                      sha256=hub.sha256(found[t]["input"]), template=str(found[t]["template"] or ""))
        if source == "rehearsal":
            (d / "rehearsal").mkdir(exist_ok=True)
            shutil.copy2(Path(found[t]["input"]).with_name(f"rehearsal_track{t}_idmap.csv"), d / "rehearsal" / f"track{t}_idmap.csv")
        print(f"TEST INPUT track{t}: {found[t]['input'].name} rows={len(rows)}", flush=True)
    (d / "inputs.json").write_text(json.dumps(meta, indent=2))
    if not meta["tracks"]:
        print("TEST INPUT: no track found at all", flush=True)
        return 5
    comps = [n for n in sess["components"] if cfg["components"][n]["kind"] == "llm"] if "llm" in parts() else []
    jobs = plan.test_llm_jobs(cfg, comps, [int(t) for t in meta["tracks"]])
    art = dict(repo=cfg["hf_repo"], ok=[], dropped=[])
    if jobs:
        pats = [f"{plan.hf_dir(cfg, n, t, s)}/*" for n, t, s in jobs]
        hub.download(cfg["hf_repo"], pats, store / "artifacts")
    for n, t, s in jobs:
        a = store / "artifacts" / plan.hf_dir(cfg, n, t, s)
        why = None
        if not (a / "fit.json").exists():
            why = "not on the HF repo"
        else:
            rec = json.loads((a / "fit.json").read_text())
            for f in plan.ADAPTER_FILES + ("dev_proba_b1.csv",):
                if not (a / f).exists() or hub.sha256(a / f) != rec["sha256"].get(f):
                    why = f"{f} missing or sha256 mismatch"
                    break
            if rec.get("smoke") or rec.get("model") != cfg["components"][n]["model"]:
                why = why or "fit.json is a smoke fit or a different model"
        if why:
            art["dropped"].append(dict(component=n, track=t, seed=s, why=why))
            print(f"ARTIFACT DROPPED {n} t{t} s{s}: {why}", flush=True)
        else:
            art["ok"].append(dict(component=n, track=t, seed=s, path=str(a)))
    (d / "artifacts.json").write_text(json.dumps(art, indent=2))
    print(f"ARTIFACTS ok={len(art['ok'])} dropped={len(art['dropped'])}", flush=True)
    return 0


# ------------------------------------------------------------------ LLM inference (GPU)
def llm(cfg: dict, name: str, work: Path, root: Path, smoke: bool = False) -> int:
    from ..c2_llm_lora.engine import LoraEngine
    d = ff_dir(work)
    arts = [a for a in json.loads((d / "artifacts.json").read_text())["ok"] if a["component"] == name]
    if not arts:
        print(f"{name}: no usable adapter (fallback rule decides)", flush=True)
        return 0
    inputs = load_inputs(work)
    eng = LoraEngine(plan.llm_cfg(cfg, name))
    if smoke:  # first adapter: 16 longest test rows at batch 1 + reproduce the stored dev probabilities of 16 dev rows
        a = arts[0]
        eng.load_adapter(a["path"])
        rows = sorted(inputs[a["track"]], key=lambda r: -(len(r["text1"]) + len(r["text2"])))[:16]
        p = eng.proba(rows, bs=1)
        stored = ensemble.read_probs(Path(a["path"]) / "dev_proba_b1.csv")
        dev = [r for r in data.read_rows(data.split_path(root, "dev", a["track"])) if r["instance_id"] in stored][:16]
        q = eng.proba(dev, bs=1)
        eng.release_adapter()
        ok_rows = len(p) == len(rows) and all(abs(sum(map(float, x)) - 1) < 1e-3 for x in p)
        la = [ensemble.argmax_label(stored[r["instance_id"]]) for r in dev]
        lb = [ensemble.argmax_label(list(map(float, x))) for x in q]
        agree = sum(x == y for x, y in zip(la, lb))
        maxdiff = max(abs(float(x) - y) for r, row in zip(dev, q) for x, y in zip(row, stored[r["instance_id"]]))
        ok = ok_rows and len(dev) == 16 and agree >= 15 and maxdiff < 0.05
        print(f"FF_TEST LLM SMOKE {'PASS' if ok else 'FAIL'} {name} t{a['track']} s{a['seed']}: test rows ok={ok_rows}, "
              f"stored-dev reproduction {agree}/16 maxdiff={maxdiff:.2e}", flush=True)
        return 0 if ok else 5
    failed = 0
    for a in arts:
        out = d / "probs" / name / f"track{a['track']}" / f"s{a['seed']}.csv"
        if out.exists():
            continue
        t0 = time.time()
        try:
            eng.load_adapter(a["path"])
            rows = inputs[a["track"]]
            p = eng.proba(rows, bs=1)
            eng.release_adapter()
            ensemble.write_probs(out, [r["instance_id"] for r in rows], p)
            print(f"FF_TEST LLM {name} t{a['track']} s{a['seed']}: {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAILED ff_test {name} t{a['track']} s{a['seed']}: {type(e).__name__}: {e}", flush=True)
            try:
                eng.release_adapter()
            except Exception:  # noqa: BLE001
                pass
        harness.snapshot_from_env()
    return 1 if failed else 0


# ------------------------------------------------------------------ mDeBERTa refit + prediction (GPU, or CPU fallback)
def _fitter():
    from ..c1 import run as c1run
    from ..c3 import final
    from ..c3.enc import EncFitter

    def predict_b1(model, tok, rows, used, device):
        import numpy as np
        return np.array(final.predict_test(lambda a, b: c1run.predict_proba(model, tok, [{"text1": a, "text2": b}], final.fp32(used), device, batch=1)[0], rows))
    return EncFitter(guard="train_loss", predict=predict_b1, fail_collapsed=True)


def enc(cfg: dict, session: int, work: Path, root: Path, shard: str = "0/1", smoke: bool = False) -> int:
    import torch
    from ..c1 import run as c1run
    from ..c3 import final
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and os.environ.get("FF_ALLOW_CPU") != "1":
        print("ff_test enc: no GPU (set FF_ALLOW_CPU=1 for the CPU fallback session)", flush=True)
        return 2
    ecfg = plan.enc_cfg(cfg)
    inputs = load_inputs(work)
    d = ff_dir(work)
    if smoke:  # 2 train steps (train mode, real max_len) on the 64 longest rows; fp32 batch-1 == fp32 batched on the 16 longest test rows
        t = sorted(inputs)[0]
        tr = sorted(data.read_rows(data.split_path(root, "train", t)), key=lambda r: -(len(r["text1"]) + len(r["text2"])))[:64]
        rows = sorted(inputs[t], key=lambda r: -(len(r["text1"]) + len(r["text2"])))[:16]
        model, tok = c1run.train_model(tr, ecfg, "plain", 0.0, 1, device, max_steps=2)
        p1 = final.predict_test(lambda a, b: c1run.predict_proba(model, tok, [{"text1": a, "text2": b}], final.fp32(ecfg), device, batch=1)[0], rows)
        pb = c1run.predict_proba(model, tok, rows, final.fp32(ecfg), device)
        c1run.free(model, device)
        maxdiff = max(abs(float(x) - float(y)) for a_, b_ in zip(p1, pb) for x, y in zip(a_, b_))
        ok = len(p1) == len(rows) and all(abs(sum(x) - 1) < 1e-3 for x in p1) and maxdiff < 1e-3
        print(f"FF_TEST ENC SMOKE {'PASS' if ok else 'FAIL'} t{t} device={device} batch1-vs-batched maxdiff={maxdiff:.2e}", flush=True)
        return 0 if ok else 5
    si, sn = (int(x) for x in shard.split("/"))
    jobs = plan.test_enc_jobs(cfg, sorted(inputs))[si::sn]
    budget = harness.Budget(harness.env_hard_stop(), ecfg.get("prior_sec_per_row", 0.0))
    fitter = _fitter()
    failed = 0
    for (n, t, s) in jobs:
        out = d / "probs" / n / f"track{t}" / f"s{s}.csv"
        if out.exists():
            continue
        train = data.read_rows(data.split_path(root, "train", t)) + data.read_rows(data.split_path(root, "dev", t))
        if not budget.can_start(len(train)):
            print(f"DEADLINE: not starting {n} t{t} s{s}", flush=True)
            (d / "STOPPED_AT_DEADLINE.txt").write_text("stopped\n")
            break
        budget.heartbeat(f"start ff_test {n} t{t} s{s} n_train={len(train)}")
        t0 = time.time()
        try:
            rows = inputs[t]
            p = fitter(train, rows, ecfg, "plain", 0.0, plan.fit_seed(s), device)
            ensemble.write_probs(out, [r["instance_id"] for r in rows], p)
            info = dict(component=n, track=t, seed=s, fit_seed=plan.fit_seed(s), seconds=round(time.time() - t0, 1), device=device, **fitter.last_info)
            (out.parent / f"s{s}.json").write_text(json.dumps(info, indent=2))
            print(f"FF_TEST ENC {n} t{t} s{s}: {len(rows)} rows {info['seconds']}s fp32_retry={info.get('fp32_retry')}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAILED ff_test {n} t{t} s{s}: {type(e).__name__}: {e}", flush=True)
        budget.record(time.time() - t0, len(train))
        budget.heartbeat(f"end ff_test {n} t{t} s{s}")
        harness.snapshot_from_env()
    return 1 if failed else 0


# ------------------------------------------------------------------ ensemble, write, validate (CPU)
DRAFT_CONTACT = "TO BE FILLED IN LOCALLY (python -m dico_nli.ff.package final --contact ...)"


def validator_smoke(root: Path, work: Path) -> int:
    """Writer + organizers' validator + zip on a dummy all-NEGATIVE_OTHER file per track (format path only)."""
    from . import package
    d = ff_dir(work) / "smoke_validator"
    files = []
    for f in sorted((ff_dir(work) / "test_ids").glob("track*.txt")):
        t = int(f.stem[5:])
        ids = package.read_ids(f)
        p = ensemble.write_submission(d / package.PRED_NAME.format(t=t), ids, {i: "NEGATIVE_OTHER" for i in ids})
        package.check_csv(root, p, ids=ids)
        files.append(p)
    fake = {int(p.name[5]): dict(group=["mdeberta_plain"], tag="system", seeds={"mdeberta_plain": [42]}) for p in files}
    listing = package.build_zip(files, d / "smoke.zip", ensemble.description("smoke", "smoke", fake))
    print(f"FF_TEST VALIDATOR SMOKE PASS {listing}", flush=True)
    return 0


def finalize(cfg: dict, root: Path, work: Path, team: str = "Annie&Leon") -> int:
    from . import package
    d = ff_dir(work)
    meta = json.loads((d / "inputs.json").read_text())
    roots = [d / "probs"]
    results, report, rc = {}, {}, 0
    for t_s in sorted(meta["tracks"], key=int):
        t = int(t_s)
        ids = package.read_ids(d / "test_ids" / f"track{t}.txt")
        r = ensemble.combine_track(cfg, roots, t, ids)
        if r is None:
            rc = 6
            report[t] = dict(file=None)
            continue
        sub = ensemble.write_submission(d / "submission" / package.PRED_NAME.format(t=t), ids, r["labels"])
        report[t] = dict(package.check_csv(root, sub, ids=ids), group=r["group"], tag=r["tag"], seeds=r["seeds"],
                         seeds_available=r["seeds_available"], component_agreement=r["component_agreement"])
        if r["tag"] != "system" or any(len(v) < len(cfg["seeds"]) for v in r["seeds"].values()):
            rc = rc or 6  # valid file, but not the full frozen system: make the owner look
        if meta["source"] == "rehearsal":
            from ..evalutil import score
            back = dict(line.split(",") for line in (d / "rehearsal" / f"track{t}_idmap.csv").read_text().splitlines()[1:])
            pred = {back[i]: lab for i, lab in r["labels"].items()}
            report[t]["rehearsal_scores_dev_in_training"] = {k: round(v, 4) for k, v in
                                                             score(root, data.split_path(root, "dev", t, "reference"), pred).items()}
        results[t] = r
    if results:
        (d / "description_draft.txt").write_text(ensemble.description(team, DRAFT_CONTACT, results))
    missing = meta.get("missing_tracks", [])
    res = dict(source=meta["source"], commit=git_sha(), tracks=report, missing_tracks=missing, n_files=len(results),
               all_full_system=rc == 0 and not missing)
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    print("FF_TEST SUMMARY", json.dumps(res), flush=True)
    if not results:
        return 1
    return rc or (6 if missing else 0)
