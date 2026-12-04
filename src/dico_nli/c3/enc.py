"""C3 encoder steps (anti seeds 7/99, plain_noswap, xlm-r-large retune) on the C1 grouped-CV protocol (same folds, scorer, OOF layout).

Rule 1: prediction = c1.run.predict_proba on the instance's own two phrases. The only retry signal is the TRAINING loss of the
same job (never the evaluated rows' predictions, unlike C1b's RobustFitter). The anti arm here is a CV/dev experiment only
(rule-1 gray zone); the submission path (c3.final) refuses it.
"""
from __future__ import annotations

import gc
import sys
from types import SimpleNamespace

from ..c1 import run as c1run

COLLAPSE_RATIO = 0.8  # training loss of the last 20% of steps above 0.8 x the first 20% = did not learn


def train_collapsed(stats: dict) -> bool:
    if not stats or stats.get("loss_last") is None:
        return False
    if not stats.get("loss_finite", True):
        return True
    return stats["loss_last"] > COLLAPSE_RATIO * stats["loss_first"]


def _is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class EncFitter:
    """fitter(train, test, cfg, arm, lam, seed, device, max_steps) -> proba (the c1.run.run_jobs contract) with last_info.

    guard="train_loss": a job whose training loss did not fall (or went non-finite) is retrained ONCE in full fp32 compute
    (autocast off) with the same seed; the evaluated rows are predicted only after that decision. OOM -> gradient checkpointing.
    """

    def __init__(self, guard: str | None = None, train=None, predict=None, free=None, fail_collapsed: bool = False):
        self.guard, self.fail_collapsed = guard, fail_collapsed
        self.train, self.predict, self.free = train or c1run.train_model, predict or c1run.predict_proba, free or c1run.free
        self.grad_ckpt = False
        self.last_info: dict = {}

    def _fit(self, train_rows, cfg, arm, lam, seed, device, max_steps):
        while True:
            c = dict(cfg, grad_ckpt=True) if self.grad_ckpt else cfg
            try:
                model, tok = self.train(train_rows, c, arm, lam, seed, device, max_steps)
                return model, tok, c
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e) or self.grad_ckpt:
                    raise
            self.grad_ckpt = True  # outside the except block so the failed graph can be freed
            print("OOM: retrying with gradient checkpointing", file=sys.stderr, flush=True)
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def __call__(self, train, test, cfg, arm, lam, seed, device, max_steps=None):
        self._assert_fp32_master(cfg)
        model, tok, used = self._fit(train, cfg, arm, lam, seed, device, max_steps)
        stats = dict(c1run.LAST_TRAIN)
        info = dict(train=stats, fp32_retry=False, grad_ckpt=self.grad_ckpt)
        smoke = max_steps is not None  # a 2-step smoke cannot drop the loss by 20%: the guard only judges real fits
        if self.guard == "train_loss" and not smoke and train_collapsed(stats):
            print(f"TRAIN-LOSS GUARD: training loss did not fall ({stats}); retraining once in full fp32", file=sys.stderr, flush=True)
            self.free(model, device)
            model, tok, used = self._fit(train, dict(cfg, autocast=False), arm, lam, seed, device, max_steps)
            stats2 = dict(c1run.LAST_TRAIN)
            info.update(fp32_retry=True, train_retry=stats2, train_collapsed=train_collapsed(stats2))
            if info["train_collapsed"] and self.fail_collapsed:  # FAILED_TRAINING: not a result (hardening brief rule 5)
                self.free(model, device)
                raise RuntimeError(f"FAILED_TRAINING: training loss did not fall after the fp32 retry ({stats2})")
        else:
            info["train_collapsed"] = train_collapsed(stats) if (self.guard and not smoke) else None
        out = self.predict(model, tok, test, used, device)  # only now: after the retry decision is final
        self.free(model, device)
        self.last_info = info
        return out

    @staticmethod
    def _assert_fp32_master(cfg: dict) -> None:
        """Master weights are fp32: c1.run.build_model loads with from_pretrained (fp32 default) and never casts the model."""
        if cfg.get("torch_dtype") not in (None, "float32"):
            raise ValueError("C3 encoders keep fp32 master weights (fp16 autocast compute only)")


def namespace(st: dict, root, out, shard: str, smoke: bool) -> SimpleNamespace:
    return SimpleNamespace(arm=st["arm"], arm_label=st["arm_id"], lambdas=[0.0], tracks=list(st["tracks"]), seeds=list(st["seeds"]),
                           mixed_seeds=list(st["mixed_seeds"]), folds=None, no_dev_check=False, shard=shard, device="auto",
                           allow_cpu=False, smoke=smoke, root=root, out=out, order="seed", deadline=None)


def run(st: dict, cfg: dict, root, out, shard: str = "0/1", smoke: bool = False) -> int:
    a = namespace(st, root, out, shard, smoke)
    return c1run.run_jobs(a, cfg, fitter=EncFitter(st.get("guard"), fail_collapsed=bool(st.get("fail_on_collapse"))))
