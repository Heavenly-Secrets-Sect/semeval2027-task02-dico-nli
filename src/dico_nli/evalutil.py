"""Scoring and fold helpers shared by the analysis and submission-side code (no pair-link logic here)."""
from __future__ import annotations

import csv
import hashlib
import random
import statistics as st
import subprocess
from pathlib import Path

from . import data


def score(root: Path, gold_path: Path, pred: dict[str, str], subset: set[str] | None = None) -> dict[str, float]:
    """Official metrics (organizers' code); `subset` restricts gold to closed groups (CV folds).

    Scoring only: the scorer needs reverse_pair_id from the reference file. Predictions never see it.
    """
    data.use_official_scorer(root)
    from evaluation_functions.io import read_reference_file
    from evaluation_functions.metrics import compute_evaluation
    gold = {g.instance_id: g for g in read_reference_file(gold_path) if subset is None or g.instance_id in subset}
    rep = compute_evaluation(gold, {k: pred[k] for k in gold})
    return {"weighted_f1": rep.weighted_f1, "hard_cons": rep.hard_cons, "soft_cons": rep.soft_cons}


def grouped_folds(pair_ids: list[str], k: int, seed: int) -> list[set[str]]:
    ids = sorted(set(pair_ids))
    random.Random(seed).shuffle(ids)
    return [set(ids[f::k]) for f in range(k)]


def merged_reference(root: Path, track: int, out: Path) -> Path:
    """train+dev reference rows in one file (ids are unique across splits)."""
    rows = []
    for split in ("train", "dev"):
        rows += data.read_rows(data.split_path(root, split, track, "reference"))
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return out


def data_hash(root: Path) -> str:
    h = hashlib.sha1()
    for p in sorted((root / "final_data").glob("*/dico_nli_*_participant_labeled.csv")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def ms(vals) -> str:
    return f"{st.mean(vals):.3f}±{st.stdev(vals) if len(vals) > 1 else 0.0:.3f}"
