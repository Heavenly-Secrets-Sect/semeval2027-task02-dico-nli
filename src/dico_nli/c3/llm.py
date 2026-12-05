"""C3 LLM QLoRA steps (Basque LLM on EU, a second LLM family on EN/ES, Qwen2.5-14B on EN) on the C2 protocol and engine.

Smoke gate (`smoke`): candidates are tried in config order, each in its own process on GPU 0 (load + 2 training steps + finite
probabilities + valid OOF/json, `c1b.check_smoke`). A gated candidate without HF_TOKEN is skipped at once. The first that
passes is written to <step>/resolved.json and used by both GPU workers; any fallback is logged loudly (FALLBACK ...).
With `fit_check`, the step is also skipped when the projected wall time of its jobs does not fit before HARD_STOP.
Rule 1: identical to C2 (one prompt per instance from its own two phrases; retry decisions on a held-out TRAINING slice only).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .. import harness
from ..c1 import run as c1run
from . import plan

CV_UNITS, DEV_UNITS, N_EVAL, N_DEV = 1714, 1760, 740, 660  # measured (C2): training units per CV fold / train->dev fit, rows evaluated


def projected_job_seconds(tok_per_s: float, cfg: dict) -> float:
    from ..c2_llm_lora import plan as p2
    return p2.job_seconds(CV_UNITS, cfg["epochs"], cfg["mean_seq_tokens"], max(1.0, tok_per_s), N_EVAL)


def fits(now: float, hard_stop: float | None, n_jobs: int, ngpu: int, sec_per_job: float, safety: float = harness.SAFETY) -> bool:
    if hard_stop is None:
        return True
    return now + safety * math.ceil(n_jobs / max(1, ngpu)) * sec_per_job <= hard_stop


def n_jobs(st: dict) -> int:
    if st.get("only"):
        return len(st["only"])
    per = 6  # 5 folds + official dev
    return sum(per * (len(st["mixed_seeds"]) if t == 4 else len(st["seeds"])) for t in st["tracks"])


def smoke_candidate(st: dict, idx: int, root: Path, out: Path) -> int:
    """Child process: 2-step smoke of candidate `idx` into out/smoke_<arm_id>."""
    from ..c2_llm_lora.engine import LoraEngine
    from ..c2_llm_lora.guard import Guarded
    cand = st["candidates"][idx]
    cfg = plan.llm_cfg(st, cand)
    d = out / f"smoke_{cand['arm_id']}"
    a = SimpleNamespace(arm="plain", arm_label=cand["arm_id"], lambdas=[0.0], tracks=list(st["tracks"]), seeds=list(st["seeds"]),
                        mixed_seeds=list(st["mixed_seeds"]), folds=None, no_dev_check=False, shard="0/1", device="auto", allow_cpu=False,
                        smoke=True, root=root, out=d, order="seed", deadline=None)
    fitter = Guarded(lambda c: LoraEngine(c), holdout_frac=cfg["holdout_frac"], floor=cfg["holdout_floor_wf1"])
    # the 2 smoke steps run in TRAIN mode on the LONGEST training rows at the real micro-batch (worst-case memory/length)
    rc = c1run.run_jobs(a, cfg, fitter=longest_rows(fitter))
    if rc == 0 and fitter.engine is not None:
        (d / "template.txt").write_text(f"{fitter.engine.template_mode}\n")
    return rc


SMOKE_ROWS = 64


def longest_rows(fitter, n: int = SMOKE_ROWS):
    """Smoke wrapper: train on the n training rows with the longest phrase pairs (whole pair_id groups kept by the units builder)."""
    def f(train, test, *args, **kw):
        keep = sorted(train, key=lambda r: -(len(r["text1"]) + len(r["text2"])))[:n]
        return fitter(keep, test, *args, **kw)
    return _Proxy(f, fitter)


class _Proxy:
    """Callable that exposes the wrapped fitter's last_info / engine (run_jobs reads last_info)."""
    def __init__(self, fn, inner):
        self._fn, self._inner = fn, inner

    def __call__(self, *a, **kw):
        return self._fn(*a, **kw)

    @property
    def last_info(self):
        return getattr(self._inner, "last_info", {})


def check_only(st: dict) -> list:
    """Targeted rerun (`only`): the real job list must contain exactly the named jobs (checked in the self-smoke, fails fast)."""
    if not st.get("only"):
        return []
    jobs = c1run.select_jobs(c1run.list_jobs([st["candidates"][0]["arm_id"]], st["tracks"], st["seeds"], st["mixed_seeds"], 5, True, "seed"), st["only"])
    names = sorted(f"t{t}_s{s}_f{f}" for t, s, f, _ in jobs)
    if names != sorted(st["only"]):
        raise SystemExit(f"SELF-SMOKE: 'only' selects {names}, expected {sorted(st['only'])}")
    print(f"ONLY {st['name']}: {len(names)} jobs {names}", flush=True)
    return names


def smoke(st: dict, root: Path, out: Path, ngpu: int = 2) -> int:
    out.mkdir(parents=True, exist_ok=True)
    check_only(st)
    res_path = out / "resolved.json"
    if res_path.exists():
        print(f"resolved already: {res_path.read_text()}", flush=True)
        return 0 if not json.loads(res_path.read_text()).get("skip") else 5
    tried = []
    for i, cand in enumerate(st["candidates"]):
        if cand.get("gated") and not os.environ.get("HF_TOKEN"):
            print(f"FALLBACK: gated candidate {cand['model']} skipped (no HF_TOKEN in this session)", flush=True)
            tried.append(dict(model=cand["model"], error="gated, no HF_TOKEN")); continue
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "dico_nli.c3.run", "--step", st["name"], "--smoke-candidate", str(i), "--root", str(root), "--out", str(out.parent)],  # child appends the step name itself (c3-r1 bug)
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), stdin=subprocess.DEVNULL)
        d = out / f"smoke_{cand['arm_id']}"
        ok = r.returncode == 0
        if ok:
            from ..c1b.check_smoke import check
            errs = check(d)
            ok = not errs
            if errs:
                print(f"SMOKE CHECK {cand['model']}: {errs}", flush=True)
        if not ok:
            print(f"FALLBACK: candidate {cand['model']} ({cand['quant']}) failed the smoke gate (rc {r.returncode}); trying the next", flush=True)
            tried.append(dict(model=cand["model"], error=f"smoke rc {r.returncode}")); continue
        rec = next(iter(c1run.load_jobs(d)), {})
        tps = float(rec.get("train_tok_per_s", 0) or 0)
        cfg = plan.llm_cfg(st, cand)
        sec = projected_job_seconds(tps, cfg)
        info = dict(arm_id=cand["arm_id"], model=cand["model"], quant=cand["quant"], candidate_index=i, fallback_used=i > 0, tried=tried,
                    smoke_seconds=round(time.time() - t0), smoke_tok_per_s=tps, peak_mem_gb=rec.get("peak_mem_gb"), micro_batch=rec.get("micro_batch"),
                    projected_sec_per_job=round(sec), n_jobs=n_jobs(st), skip=False)
        if st.get("fit_check") and not fits(time.time(), harness.env_hard_stop(), n_jobs(st), ngpu, sec):
            info.update(skip=True, reason=f"projected {n_jobs(st)} jobs x {sec / 3600:.2f} h on {ngpu} GPUs does not fit before HARD_STOP")
            print(f"SKIP {st['name']}: {info['reason']}", flush=True)
        if i > 0:
            print(f"FALLBACK USED for {st['name']}: {cand['model']} ({cand['arm_id']}) after {tried}", flush=True)
        res_path.write_text(json.dumps(info, indent=2))
        if info["skip"]:
            (out / "SKIPPED.txt").write_text(info["reason"] + "\n")
            return 0 if st.get("skip_ok") else 5  # fit-check skip only; run_kaggle.sh still counts a SKIPPED step as a failure (rc 6)
        return 0
    info = dict(skip=True, tried=tried, reason="no candidate passed the smoke gate")
    res_path.write_text(json.dumps(info, indent=2))
    (out / "SKIPPED.txt").write_text(info["reason"] + "\n")
    print(f"SMOKE GATE FAILED for every candidate of {st['name']}: {tried}", flush=True)
    return 5  # never exit 0 when nothing can run (c3-r1 s7 reported 'done' with 0 jobs)


def resolved(st: dict, out: Path) -> dict | None:
    p = out / "resolved.json"
    if not p.exists():
        return None
    info = json.loads(p.read_text())
    return None if info.get("skip") else info


def run(st: dict, root: Path, out: Path, shard: str = "0/1") -> int:
    info = resolved(st, out)
    if info is None:
        print(f"{st['name']}: no resolved candidate (smoke gate failed or skipped); nothing to run", flush=True)
        return 5
    cand = st["candidates"][info["candidate_index"]]
    cfg = plan.llm_cfg(st, cand)
    from ..c2_llm_lora.engine import LoraEngine
    from ..c2_llm_lora.guard import Guarded
    a = SimpleNamespace(arm="plain", arm_label=cand["arm_id"], lambdas=[0.0], tracks=list(st["tracks"]), seeds=list(st["seeds"]),
                        mixed_seeds=list(st["mixed_seeds"]), folds=None, no_dev_check=False, shard=shard, device="auto", allow_cpu=False,
                        smoke=False, root=root, out=out, order="seed", deadline=None, only=st.get("only"))
    fitter = Guarded(lambda c: LoraEngine(c), holdout_frac=cfg["holdout_frac"], floor=cfg["holdout_floor_wf1"])
    return c1run.run_jobs(a, cfg, fitter=fitter)
