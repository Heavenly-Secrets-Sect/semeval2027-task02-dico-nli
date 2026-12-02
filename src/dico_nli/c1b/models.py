"""Model-id resolution with availability fallback and per-model config merging (no torch import)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

BASE_KEYS = ("lr", "head_lr", "pool", "grad_ckpt", "freeze_embeddings")


def merge_cfg(cfg: dict, key: str) -> dict:
    """Base config + per-model overrides; `models`/`sessions` are dropped from the merged config."""
    if key not in cfg["models"]:
        raise SystemExit(f"unknown model key {key!r}; known: {sorted(cfg['models'])}")
    mc = cfg["models"][key]
    out = {k: v for k, v in cfg.items() if k not in ("models", "sessions")}
    out.update({k: v for k, v in mc.items() if k in BASE_KEYS})
    if "head_lr" not in mc and "lr" in mc:
        out["head_lr"] = mc["lr"]
    out["model_key"] = key
    return out


def hf_available(model_id: str) -> bool:
    """True if config and tokenizer of `model_id` can be loaded (downloads only these small files)."""
    from transformers import AutoConfig, AutoTokenizer
    AutoConfig.from_pretrained(model_id)
    AutoTokenizer.from_pretrained(model_id)
    return True


def resolve_model(mc: dict, check: Callable[[str], bool] = hf_available) -> dict:
    """Try `candidates` in order, then `fallback`. Returns {"model", "fallback_used", "tried", "skip"}.

    skip=True when the fallback would be used and mc["skip_if_fallback"] is set (the fallback duplicates the reference arm).
    """
    tried = []
    for cand in mc["candidates"]:
        try:
            if check(cand):
                return {"model": cand, "fallback_used": False, "tried": tried, "skip": False}
        except Exception as e:  # noqa: BLE001  (offline, removed, gated, missing tokenizer files ...)
            tried.append({"model": cand, "error": repr(e)[:300]})
    fb = mc.get("fallback")
    if not fb:
        raise SystemExit(f"none of {mc['candidates']} is available and no fallback is configured: {tried}")
    return {"model": fb, "fallback_used": True, "tried": tried, "skip": bool(mc.get("skip_if_fallback"))}


def session_plan(cfg: dict, session: int) -> dict:
    plan = cfg["sessions"].get(str(session))
    if plan is None:
        raise SystemExit(f"no plan for session {session}; known: {sorted(cfg['sessions'])}")
    return plan


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
