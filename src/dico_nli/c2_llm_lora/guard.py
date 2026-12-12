"""Held-out sanity guard and OOM handling around one LoRA fit. Pure python (the engine is injected), unit-testable.

Rule-1 / protocol note: any retry decision here uses ONLY a held-out slice of the TRAINING rows (`split_holdout`), never the
evaluated rows' predictions (unlike C1b's RobustFitter). Test predictions are computed after the decision is final.
"""
from __future__ import annotations

import math
import random
import sys

CLASSES = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]


def split_holdout(rows: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out ~frac of the pair_id groups of the TRAINING rows (a pair and its reverse stay together). Training-time only."""
    ids = sorted({r["pair_id"] for r in rows})
    random.Random(seed).shuffle(ids)
    k = max(1, math.ceil(frac * len(ids))) if frac > 0 and len(ids) >= 2 else 0
    held = set(ids[:k])
    return [r for r in rows if r["pair_id"] not in held], [r for r in rows if r["pair_id"] in held]


def weighted_f1(gold: list[str], pred: list[str]) -> float:
    n = len(gold)
    if n == 0:
        return 0.0
    tot = 0.0
    for c in set(gold):
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        f = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
        tot += f * sum(1 for g in gold if g == c)
    return tot / n


def verdict(proba, gold: list[str], min_n: int = 40, floor: float = 0.35) -> dict:
    """Is the fit usable? Bad if any probability is non-finite, one class is predicted for >= min_n held-out rows, or weighted F1 < floor.
    `proba`: list/array of rows x 4 aligned with CLASSES; `gold`: the held-out TRAINING labels."""
    rows = [list(map(float, p)) for p in proba]
    finite = all(math.isfinite(x) for p in rows for x in p)
    pred = [CLASSES[max(range(4), key=lambda i: p[i])] for p in rows] if finite else []
    n_classes = len(set(pred))
    f1 = weighted_f1(gold, pred) if finite else 0.0
    bad = (not finite) or (len(rows) >= min_n and (n_classes == 1 or f1 < floor))
    return dict(bad=bool(bad), finite=finite, n=len(rows), n_pred_classes=n_classes, val_wf1=round(f1, 4))


LOSS_RATIO = 0.8  # training sanity: mean loss of the last 20% of micro-steps must be <= 0.8 x the first 20%, and finite


class TrainingFailed(RuntimeError):
    """FAILED_TRAINING: the fit did not learn after one retry; the job is NOT a result (no json written)."""


def loss_ok(stats: dict) -> bool:
    a, b = stats.get("loss_first"), stats.get("loss_last")
    if a is None or b is None:
        return True
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return False
    return float(b) <= LOSS_RATIO * float(a)


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class Guarded:
    """fitter(train, test, cfg, arm, lam, seed, device, max_steps) -> proba, the c1.run.run_jobs fitter contract.

    `engine_factory(cfg)` returns an engine with: train(fit_rows, cfg, seed, lr_scale, micro) -> stats dict; proba(rows) -> array;
    release(). OOM -> halve the micro-batch (same effective batch via grad accumulation), up to `max_mb_level`.
    """

    def __init__(self, engine_factory, holdout_frac: float = 0.04, floor: float = 0.35, max_mb_level: int = 2):
        self.factory, self.frac, self.floor, self.max_mb = engine_factory, holdout_frac, floor, max_mb_level
        self.mb_level = 0  # persists across jobs: once a micro-batch size OOMed it will OOM again
        self.last_info: dict = {}
        self.engine = None
        self.on_final = None  # FF: callback(engine, info) once the retry decision is final, before the evaluated rows are predicted

    def _train(self, fit_rows, cfg, seed, lr_scale):
        while True:
            micro = max(1, cfg["micro_batch"] >> self.mb_level)
            try:
                return self.engine.train(fit_rows, cfg, seed, lr_scale, micro), micro
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or self.mb_level >= self.max_mb:
                    raise
            # recover OUTSIDE the except block: inside it the traceback still references the activations and the
            # optimizer, so empty_cache would free nothing and the retry would OOM again
            self.mb_level += 1
            print(f"OOM: retrying with micro-batch {max(1, cfg['micro_batch'] >> self.mb_level)}", file=sys.stderr, flush=True)
            self.engine.recover()

    def __call__(self, train, test, cfg, arm, lam, seed, device, max_steps=None):
        if self.engine is None:
            self.engine = self.factory(cfg)
        smoke = max_steps is not None
        fit_rows, val_rows = (train, []) if smoke else split_holdout(train, self.frac, seed)
        cfg = dict(cfg, max_steps=max_steps)
        info = dict(n_fit=len(fit_rows), n_val=len(val_rows), retried=False)
        scale, s = 1.0, seed
        for attempt in (0, 1):
            stats, micro = self._train(fit_rows, cfg, s, scale)
            info.update(stats, micro_batch=micro, lr=cfg["lr"] * scale, attempt=attempt)
            if smoke or not val_rows:
                v = dict(bad=False, skipped=True)
                break
            v = verdict(self.engine.proba(val_rows), [r["label"] for r in val_rows], floor=self.floor)
            if not loss_ok(stats):
                v = dict(v, bad=True, loss_not_falling=True)
            info["val"] = v
            if not v["bad"]:
                break
            if attempt == 1:  # still bad after the retry: FAILED_TRAINING, never a result (hardening brief rule 5)
                self.engine.release_adapter()
                raise TrainingFailed(f"FAILED_TRAINING after one retry: {v} loss {stats.get('loss_first')} -> {stats.get('loss_last')}")
            print(f"held-out train split says the fit failed ({v}); retrying once at half lr, new seed", file=sys.stderr, flush=True)
            self.engine.release_adapter()
            info["retried"], scale, s = True, 0.5, seed + 7919
        info["val_failed"] = bool(v.get("bad"))
        if self.on_final is not None:
            self.on_final(self.engine, info)  # e.g. save the adapter; the evaluated rows are not touched here
        out = self.engine.proba(test)  # only now: after the retry decision is final
        if not all(math.isfinite(float(x)) for row in out for x in row):
            self.engine.release_adapter()
            raise FloatingPointError("non-finite probabilities (fp16 overflow?)")
        self.engine.release_adapter()
        self.last_info = info
        return out
