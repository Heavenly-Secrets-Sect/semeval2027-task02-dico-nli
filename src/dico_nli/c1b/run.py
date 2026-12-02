"""C1b driver: one encoder (`--model-key`) on the C1 grouped-CV protocol, plain head only (rule 1 safe).

    python -m dico_nli.c1b.run --model-key xlmr_large --out results/c1b --root data/task-repo [--smoke]
    python -m dico_nli.c1b.run --model-key xlmr_large --out results/c1b --mode aggregate

Reuses dico_nli.c1.run (jobs, folds, OOF files, resume-safety). Differences: 5 seeds, seed-major job order,
deadline guard, OOM and collapse fallbacks, model-id resolution with fallback. The `anti` arm is refused here.
Prediction depends on the instance's own two phrases only; pair links are used by training only (c1.units).
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

from ..c1 import run as c1run
from . import models

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "c1b_encoders.json"


class RobustFitter:
    """Wraps c1.run.fit_predict: OOM -> gradient checkpointing -> frozen embeddings; collapse (one class) -> one retry at half lr.

    The collapse check looks only at the distribution of predicted labels (no gold labels).
    """

    def __init__(self, inner=None):
        self.inner = inner or c1run.fit_predict
        self.mem_level = 0  # 0 as configured, 1 + grad_ckpt, 2 + frozen word embeddings
        self.last_info: dict = {}

    @staticmethod
    def _is_oom(e: BaseException) -> bool:
        return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()

    def _cfg(self, cfg: dict, lr_scale: float = 1.0) -> dict:
        c = dict(cfg, lr=cfg["lr"] * lr_scale, head_lr=cfg.get("head_lr", cfg["lr"]) * lr_scale)
        if self.mem_level >= 1:
            c["grad_ckpt"] = True
        if self.mem_level >= 2:
            c["freeze_embeddings"] = True
        return c

    def _attempt(self, train, test, cfg, arm, lam, seed, device, max_steps, lr_scale=1.0):
        while True:
            try:
                return self.inner(train, test, self._cfg(cfg, lr_scale), arm, lam, seed, device, max_steps=max_steps)
            except Exception as e:  # noqa: BLE001
                if not self._is_oom(e) or self.mem_level >= 2:
                    raise
                self.mem_level += 1
                print(f"OOM: retrying with memory level {self.mem_level}", file=sys.stderr, flush=True)
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

    def __call__(self, train, test, cfg, arm, lam, seed, device, max_steps=None):
        proba = self._attempt(train, test, cfg, arm, lam, seed, device, max_steps)
        retried = False
        if max_steps is None and len(test) >= 50 and len(set(proba.argmax(1).tolist())) == 1:
            print("collapsed to one class: retrying once at half lr, new seed", file=sys.stderr, flush=True)
            proba, retried = self._attempt(train, test, cfg, arm, lam, seed + 7919, device, max_steps, 0.5), True
        self.last_info = dict(mem_level=self.mem_level, collapse_retry=retried,
                              collapsed=bool(len(test) >= 50 and len(set(proba.argmax(1).tolist())) == 1))
        return proba


def build_parser(cfg: dict):
    ap = c1run.build_parser(cfg, DEFAULT_CONFIG)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--deadline-epoch", type=float, help="do not start jobs that would end after this unix time")
    return ap


def main(argv=None) -> int:
    cfg = c1run.load_config(argv, DEFAULT_CONFIG)
    a = build_parser(cfg).parse_args(argv)
    if a.arm != "plain":
        print("c1b runs the rule-1-safe plain head only (the anti head is a gray zone, never here)", file=sys.stderr)
        return 2
    mcfg = models.merge_cfg(cfg, a.model_key)
    mc = cfg["models"][a.model_key]
    out = a.out / a.model_key
    out.mkdir(parents=True, exist_ok=True)
    rpath = out / "resolved_model.json"
    if rpath.exists():
        res = json.loads(rpath.read_text())
    else:
        res = models.resolve_model(mc) if a.mode == "run" else {"model": mc["candidates"][0], "skip": False}
        if a.mode == "run":
            tmp = rpath.with_suffix(f".{os.getpid()}.tmp")  # two GPU workers may resolve concurrently
            tmp.write_text(json.dumps(res, indent=2)); tmp.replace(rpath)
    print(f"model {a.model_key}: {res['model']} (fallback_used={res.get('fallback_used')}, skip={res.get('skip')})", flush=True)
    mcfg["model"] = res["model"]
    a.out = out
    a.order, a.deadline = "seed", a.deadline_epoch
    if mc.get("tracks"):
        a.tracks = [t for t in a.tracks if t in mc["tracks"]]
    if a.mode == "aggregate":
        c1run.aggregate(out, mcfg, a.cycle if a.cycle != "C1" else "C1b", a.root, prefix=f"c1b_{a.model_key}")
        return 0
    if a.mode != "run":
        print("only --mode run|aggregate", file=sys.stderr)
        return 2
    if res.get("skip"):
        print(f"SKIP {a.model_key}: {res['tried']}", flush=True)
        return 0
    return c1run.run_jobs(a, mcfg, fitter=RobustFitter())


if __name__ == "__main__":
    sys.exit(main())
