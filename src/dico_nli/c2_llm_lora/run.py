"""C2 driver: LoRA-adapted LLM classifier on the C1 grouped-CV protocol (same folds, seeds, scorer, OOF layout, resume-safety).

    python -m dico_nli.c2_llm_lora.run --tracks 1 --out results/c2 --root data/task-repo [--smoke] [--model M --quant nf4|fp16]
    python -m dico_nli.c2_llm_lora.run --mode aggregate --out results/c2
    python -m dico_nli.c2_llm_lora.run --mode project --out results/c2_smoke   # time arithmetic from a smoke run

Rule 1: one prompt per instance from its own two phrases; the pair link is used only to build training units (c1.units) and the
held-out sanity split (training rows only). Nothing here imports dico_nli.analysis. GPU required; the anti head is never available.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..c1 import run as c1run
from . import plan
from .guard import Guarded

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "c2_llm_lora_qwen25_7b.json"


def session_tracks(cfg: dict, session: int) -> list[int]:
    p = cfg["sessions"].get(str(session))
    if p is None:
        raise SystemExit(f"no plan for session {session}; known: {sorted(cfg['sessions'])}")
    return p["tracks"]


def job_extras(out: Path) -> dict:
    """Health numbers over finished jobs (no gold labels involved): retries, failed sanity checks, throughput, memory, models."""
    recs = c1run.load_jobs(out)
    ok = [r for r in recs if not r.get("smoke")]
    return dict(
        n_jobs=len(ok), models=sorted({f"{r.get('model')}" for r in ok}),
        retried=sum(1 for r in ok if r.get("retried")), val_failed=sum(1 for r in ok if r.get("val_failed")),
        mean_train_tok_per_s=round(sum(r.get("train_tok_per_s", 0) for r in ok) / max(1, len(ok))),
        max_peak_mem_gb=max([r.get("peak_mem_gb", 0) for r in ok] or [0]),
        gpu_hours=round(sum(r["seconds"] for r in ok) / 3600, 3), min_micro_batch=min([r.get("micro_batch", 99) for r in ok] or [0]))


def project(smoke_dir: Path, cfg: dict, ngpu: int = 2) -> dict:
    recs = [r for r in c1run.load_jobs(smoke_dir) if r.get("smoke")]
    if not recs:
        raise SystemExit(f"no smoke job under {smoke_dir}")
    tps = max(1.0, float(recs[0].get("train_tok_per_s", 0)) or 1.0)
    units, units_dev, n_eval, n_dev = 1714, 1760, 740, 660  # measured on the data (EN/ES/EU identical): training_units of a CV train fold / of train
    seq = cfg["mean_seq_tokens"]
    sec_cv = plan.job_seconds(units, cfg["epochs"], seq, tps, n_eval)
    sec_dev = plan.job_seconds(units_dev, cfg["epochs"], seq, tps, n_dev)
    jobs = len(cfg["seeds"]) * (cfg["folds"] * sec_cv + sec_dev)
    res = dict(smoke_train_tok_per_s=tps, peak_mem_gb=recs[0].get("peak_mem_gb"), sec_per_cv_job=round(sec_cv), sec_per_dev_job=round(sec_dev),
               session=plan.session_hours(1, jobs, ngpu), note="smoke tok/s includes warm-up, so this is an upper bound on hours")
    (smoke_dir / "projection.json").write_text(json.dumps(res, indent=2))
    print("PROJECTION", json.dumps(res), flush=True)
    return res


def build_parser(cfg: dict):
    ap = c1run.build_parser(cfg, DEFAULT_CONFIG)
    ap.set_defaults(out=Path("results/c2"), arm="plain", cycle="C2")
    next(x for x in ap._actions if x.dest == "mode").choices.append("project")
    ap.add_argument("--quant", choices=["nf4", "fp16"])
    ap.add_argument("--deadline-epoch", type=float, help="do not start jobs that would end after this unix time")
    return ap


def main(argv=None) -> int:
    cfg = c1run.load_config(argv, DEFAULT_CONFIG)
    a = build_parser(cfg).parse_args(argv)
    if a.arm != "plain":
        print("c2 has no anti head (rule-1 gray zone); single-pass prompt classifier only", file=sys.stderr)
        return 2
    if a.model:
        cfg["model"] = a.model
    if a.quant:
        cfg["quant"] = a.quant
    a.arm_label, a.order, a.deadline = "llm_lora", "seed", a.deadline_epoch
    if a.mode == "project":
        project(a.out, cfg); return 0
    if a.mode == "aggregate":
        c1run.aggregate(a.out, cfg, a.cycle, a.root, prefix="c2")
        ex = job_extras(a.out)
        (a.out / "extras.json").write_text(json.dumps(ex, indent=2))
        print("EXTRAS", json.dumps(ex)); return 0
    if a.mode != "run":
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "resolved_model.json").write_text(json.dumps(dict(model=cfg["model"], quant=cfg["quant"]), indent=2))
    from .engine import LoraEngine
    fitter = Guarded(lambda c: LoraEngine(c), holdout_frac=cfg["holdout_frac"], floor=cfg["holdout_floor_wf1"])
    return c1run.run_jobs(a, cfg, fitter=fitter)


if __name__ == "__main__":
    sys.exit(main())
