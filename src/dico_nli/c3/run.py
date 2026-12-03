"""C3 driver (one step per call; run_kaggle.sh loops over the session's steps).

    python -m dico_nli.c3.run --list-steps --session 1
    python -m dico_nli.c3.run --step anti_s7s99 --smoke --root R --out W/c3        # smoke gate (fails fast, minutes)
    python -m dico_nli.c3.run --step anti_s7s99 --root R --out W/c3 --shard 0/2    # one GPU worker
    python -m dico_nli.c3.run --step anti_s7s99 --mode aggregate --root R --out W/c3

Each step writes to <out>/<step>/ (jobs/<arm>/..., oof/<arm>/..., summary.json, runs_rows.csv). Resume-safe per job; the job-start
guard reads HARD_STOP from the environment. Nothing here imports dico_nli.analysis (rule 1; tests/test_rule1.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import data
from ..c1 import run as c1run
from . import plan


def aggregate(st: dict, root: Path, d: Path) -> int:
    kind = st["kind"]
    if kind == "final_dry":
        recs = [json.loads(p.read_text()) for p in sorted(d.glob("track*/check.json"))]
        res = dict(tracks=[r["track"] for r in recs], all_ok=bool(recs) and all(r["ok"] for r in recs), checks=recs)
        (d / "summary.json").write_text(json.dumps(res, indent=2))
        print("FINAL_DRY SUMMARY", json.dumps({k: v for k, v in res.items() if k != "checks"}), flush=True)
        return 0
    if kind == "icl" and st["k"] == 0:
        from .icl import finalize_zero_shot
        print("ZS", json.dumps(finalize_zero_shot(st, root, d)), flush=True)
    if not (d / "jobs").is_dir():
        print(f"{st['name']}: no finished jobs", flush=True)
        return 0
    if kind == "llm":
        from .llm import resolved
        info = resolved(st, d) or {}
        cand = st["candidates"][info.get("candidate_index", 0)]
        cfg = plan.llm_cfg(st, cand)
    elif kind == "icl":
        cfg = plan.llm_cfg(st)
        cfg.update(lr=0.0, epochs=0)
    else:
        cfg = plan.enc_cfg(st)
    cfg.setdefault("kill_A_hardcons_margin", 0.02)
    c1run.aggregate(d, cfg, "C3", root, prefix=st.get("prefix", "c3"))
    if kind == "llm":
        from ..c2_llm_lora.run import job_extras
        (d / "extras.json").write_text(json.dumps(job_extras(d), indent=2))
    if kind == "enc":
        recs = [r for r in c1run.load_jobs(d) if not r.get("smoke")]
        ex = dict(n_jobs=len(recs), fp32_retries=sum(1 for r in recs if r.get("fp32_retry")),
                  train_collapsed=sum(1 for r in recs if r.get("train_collapsed")), grad_ckpt=sum(1 for r in recs if r.get("grad_ckpt")))
        (d / "extras.json").write_text(json.dumps(ex, indent=2))
        print("EXTRAS", json.dumps(ex), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=plan.CONFIG)
    ap.add_argument("--list-steps", action="store_true")
    ap.add_argument("--session", type=int)
    ap.add_argument("--step")
    ap.add_argument("--mode", choices=["run", "aggregate"], default="run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-candidate", type=int, help="internal: smoke one LLM candidate in this process")
    ap.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("results/c3"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ngpu", type=int, default=2)
    a = ap.parse_args(argv)
    cfg_all = plan.load(a.config)
    if a.list_steps:
        print(" ".join(plan.session_steps(cfg_all, a.session)))
        return 0
    st = plan.step(cfg_all, a.step)
    d = a.out / st["name"]
    kind = st["kind"]
    if a.mode == "aggregate":
        return aggregate(st, a.root, d)
    if kind == "llm":
        from . import llm
        if a.smoke_candidate is not None:
            return llm.smoke_candidate(st, a.smoke_candidate, a.root, d)
        return llm.smoke(st, a.root, d, a.ngpu) if a.smoke else llm.run(st, a.root, d, a.shard)
    if kind == "enc":
        from . import enc
        return enc.run(st, plan.enc_cfg(st), a.root, (a.out / "smoke" / st["name"]) if a.smoke else d, a.shard, a.smoke)
    if kind == "final_dry":
        from . import final
        return final.run(st, plan.enc_cfg(st), a.root, (a.out / "smoke" / st["name"]) if a.smoke else d, a.shard, a.smoke)
    if kind == "icl":
        from . import icl
        return icl.run(st, plan.llm_cfg(st), a.root, (a.out / "smoke" / st["name"]) if a.smoke else d, a.shard, a.smoke)
    print(f"unknown kind {kind}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
