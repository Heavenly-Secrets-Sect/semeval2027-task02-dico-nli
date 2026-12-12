"""FINAL-FIT plan (pure python, no torch): components, jobs, fit seeds, HF paths, per-component configs.

Frozen by PROTOCOL.md 2026-12-12. A job = (component, track, seed); fit seed = seed x 100 (= the official-dev job seed of
C1/C2/C3 for that training seed). Fits use official train + dev of the job's own track only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / os.environ.get("FF_CONFIG", "configs/ff_round.json")
ENC_BASE = ROOT / "configs" / "c1_encoder_mdeberta.json"
LLM_BASE = ROOT / "configs" / "c2_llm_lora_qwen25_7b.json"
TRACKS = (1, 2, 3, 4)


def load(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def fit_seed(seed: int) -> int:
    return seed * 100


def comp(cfg: dict, name: str) -> dict:
    if name not in cfg["components"]:
        raise SystemExit(f"unknown component {name!r}; known: {sorted(cfg['components'])}")
    return dict(cfg["components"][name], name=name)


def llm_cfg(cfg: dict, name: str) -> dict:
    """c2 LoRA config (the config every LLM row of C2/C3 used) + this component's model/quant."""
    c = comp(cfg, name)
    if c["kind"] != "llm":
        raise ValueError(f"{name} is not an LLM component")
    base = json.loads(LLM_BASE.read_text())
    for k in ("candidates", "candidates_note", "sessions", "reference"):
        base.pop(k, None)
    base.update(model=c["model"], quant=c["quant"], seeds=list(cfg["seeds"]), prior_sec_per_row=c.get("prior_sec_per_row", 0.0))
    base.update(c.get("overrides", {}))
    return base


def enc_cfg(cfg: dict, name: str = "mdeberta_plain") -> dict:
    c = comp(cfg, name)
    base = json.loads(ENC_BASE.read_text())
    if base["model"] != c["model"]:
        raise ValueError(f"{name}: model {c['model']} differs from {ENC_BASE.name}")
    base.update(c.get("overrides", {}))
    base["prior_sec_per_row"] = c.get("prior_sec_per_row", 0.0)
    return base


def fit_jobs(cfg: dict, session: int) -> list[tuple[str, int, int]]:
    """Seed-major (a cut session still holds complete seeds), tracks interleaved."""
    s = cfg["fit_sessions"].get(str(session))
    if s is None:
        raise SystemExit(f"no ff_fit session {session}; known: {sorted(cfg['fit_sessions'], key=int)}")
    return [(s["component"], t, seed) for seed in cfg["seeds"] for t in s["tracks"]]


def test_session(cfg: dict, session: int) -> dict:
    s = cfg["test_sessions"].get(str(session))
    if s is None:
        raise SystemExit(f"no ff_test session {session}; known: {sorted(cfg['test_sessions'], key=int)}")
    return s


def test_llm_jobs(cfg: dict, components: list[str], tracks: list[int]) -> list[tuple[str, int, int]]:
    return [(n, t, s) for n in components if cfg["components"][n]["kind"] == "llm"
            for t in cfg["components"][n]["tracks"] if t in tracks for s in cfg["seeds"]]


def test_enc_jobs(cfg: dict, tracks: list[int], name: str = "mdeberta_plain") -> list[tuple[str, int, int]]:
    """Mixed (the long fits) first so the two GPU shards (i::2) each get some of them."""
    ts = [t for t in cfg["components"][name]["tracks"] if t in tracks]
    order = sorted(ts, key=lambda t: (t != 4, t))
    return [(name, t, s) for t in order for s in cfg["seeds"]]


def hf_dir(cfg: dict, name: str, track: int, seed: int) -> str:
    return f"{cfg['hf_prefix']}/{name}/track{track}/s{seed}"


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
FIT_FILES = ADAPTER_FILES + ("fit.json", "dev_proba.csv", "dev_proba_b1.csv")


def validate(cfg: dict) -> list[str]:
    errs = []
    if len(cfg["seeds"]) != 5 or sorted(cfg["seeds"]) != sorted([42, 123, 2024, 7, 99]):
        errs.append(f"seeds {cfg['seeds']} != the frozen 42/123/2024/7/99")
    if not 1 <= cfg["min_seeds"] <= len(cfg["seeds"]):
        errs.append("min_seeds out of range")
    for t in TRACKS:
        sysd = cfg["systems"].get(str(t))
        if sysd is None:
            errs.append(f"no system for track {t}")
            continue
        for group in [sysd["members"]] + sysd["fallbacks"]:
            for n in group:
                if n not in cfg["components"]:
                    errs.append(f"track {t}: unknown component {n}")
                elif t not in cfg["components"][n]["tracks"]:
                    errs.append(f"track {t}: component {n} is not fitted on track {t}")
    covered = set()
    for k, s in cfg["fit_sessions"].items():
        c = cfg["components"].get(s["component"])
        if c is None or c["kind"] != "llm":
            errs.append(f"fit session {k}: component {s['component']} is not an LLM component")
            continue
        for t in s["tracks"]:
            if t not in c["tracks"]:
                errs.append(f"fit session {k}: track {t} not in {s['component']} tracks")
            covered.add((s["component"], t))
    for n, c in cfg["components"].items():
        if c["kind"] == "llm":
            for t in c["tracks"]:
                if (n, t) not in covered:
                    errs.append(f"{n} track {t} has no fit session")
    for k, s in cfg["test_sessions"].items():
        for n in s["components"]:
            if n not in cfg["components"]:
                errs.append(f"test session {k}: unknown component {n}")
    if "/" not in cfg["hf_repo"] or "/" not in cfg["test_hf_repo"]:
        errs.append("hf repos must be full <owner>/<name> ids")
    return errs
