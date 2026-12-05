"""C3 plan: sessions -> steps -> configs (pure python, no torch). Arm ids are immutable once used."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / os.environ.get("C3_CONFIG", "configs/c3_round.json")  # c3-r2: configs/c3r2_round.json; c3-r4: configs/c3r4_round.json
ENC_BASE = ROOT / "configs" / "c1_encoder_mdeberta.json"
LLM_BASE = ROOT / "configs" / "c2_llm_lora_qwen25_7b.json"
ARM_ID = re.compile(r"^[a-z0-9][a-z0-9_.\-]*$")
KINDS = ("enc", "final_dry", "icl", "llm")
ONLY = re.compile(r"^t([1-4])_s(\d+)_f([0-4]|dev)$")


def load(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def session_steps(cfg: dict, session: int) -> list[str]:
    s = cfg["sessions"].get(str(session))
    if s is None:
        raise SystemExit(f"no C3 session {session}; known: {sorted(cfg['sessions'], key=int)}")
    return list(s["steps"])


def step(cfg: dict, name: str) -> dict:
    if name not in cfg["steps"]:
        raise SystemExit(f"unknown C3 step {name!r}; known: {sorted(cfg['steps'])}")
    st = dict(cfg["steps"][name])
    st.setdefault("seeds", list(cfg["seeds"]))
    st.setdefault("mixed_seeds", [42])
    st["name"] = name
    return st


def arm_ids(st: dict) -> list[str]:
    if st["kind"] == "llm":
        return [c["arm_id"] for c in st["candidates"]]
    if st["kind"] == "final_dry":
        return ["final_dry"]
    return [st["arm_id"]]


def enc_cfg(st: dict) -> dict:
    """c1 mDeBERTa config + step overrides (+ the step's prior)."""
    cfg = json.loads(ENC_BASE.read_text())
    cfg.update(st.get("overrides", {}))
    cfg["prior_sec_per_row"] = st.get("prior_sec_per_row", 0.0)
    return cfg


def llm_cfg(st: dict, cand: dict | None = None) -> dict:
    """c2 LoRA config + step seeds/tracks + candidate model/quant/overrides."""
    cfg = json.loads(LLM_BASE.read_text())
    cfg["seeds"], cfg["mixed_seeds"] = st["seeds"], st["mixed_seeds"]
    if cand is None:
        cand = {"model": st.get("model", cfg["model"]), "quant": st.get("quant", cfg["quant"]), "prior_sec_per_row": st.get("prior_sec_per_row", 0.0)}
    cfg["model"], cfg["quant"] = cand["model"], cand["quant"]
    cfg.update(st.get("overrides", {}) if st["kind"] == "icl" else {})  # icl: e.g. answer_prefill
    cfg.update(cand.get("overrides", {}))
    cfg["prior_sec_per_row"] = cand.get("prior_sec_per_row", st.get("prior_sec_per_row", 0.0))
    return cfg


def validate(cfg: dict) -> list[str]:
    errs, seen = [], {}  # arm id -> (step, tracks); one arm may span steps only on disjoint tracks (e.g. fam2 EN / ES)
    for k, s in cfg["sessions"].items():
        for name in s["steps"]:
            if name not in cfg["steps"]:
                errs.append(f"session {k}: unknown step {name}")
    for name in cfg["steps"]:
        st = step(cfg, name)
        if st["kind"] not in KINDS:
            errs.append(f"{name}: kind {st['kind']}")
        for a in arm_ids(st):
            if not ARM_ID.match(a):
                errs.append(f"{name}: bad arm id {a!r}")
            if a in seen and seen[a][0] != name and set(seen[a][1]) & set(st["tracks"]):
                errs.append(f"arm id {a} used by {seen[a][0]} and {name} on overlapping tracks")
            seen.setdefault(a, (name, st["tracks"]))
        for j in st.get("only", []):  # targeted reruns: every named job must belong to the step's tracks/seeds
            m = ONLY.match(j)
            if not m or int(m[1]) not in st["tracks"] or int(m[2]) not in (st["mixed_seeds"] if m[1] == "4" else st["seeds"]):
                errs.append(f"{name}: bad 'only' job {j!r}")
    return errs

