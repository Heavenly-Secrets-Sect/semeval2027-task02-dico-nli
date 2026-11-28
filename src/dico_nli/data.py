"""Load DiCo-NLI tracks and link each ordered pair to its reverse."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
DEFAULT_ROOT = Path("data/task-repo")


def use_official_scorer(root: Path = DEFAULT_ROOT) -> None:
    """Make the organizers' `evaluation_functions` package importable."""
    if not (root / "evaluation_functions").is_dir():
        raise SystemExit(f"{root}/evaluation_functions not found: put the task repo under data/ (see README)")
    if str(root.resolve()) not in sys.path:
        sys.path.insert(0, str(root.resolve()))


def split_path(root: Path, split: str, track: int, kind: str = "participant_labeled") -> Path:
    return root / "final_data" / split / f"dico_nli_{split}_track{track}_{kind}.csv"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def link_reverses(rows: list[dict[str, str]]) -> list[int]:
    """For each row, index of its reverse (same pair_id, texts swapped) or -1.

    Uses only text, language and pair_id, so it works on unlabeled test files too.
    """
    def key(r, swap=False):
        t = (r["text1"], r["text2"], r.get("text1_lang", ""), r.get("text2_lang", ""))
        return (r["pair_id"], t[1], t[0], t[3], t[2]) if swap else (r["pair_id"],) + t

    by_key: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        by_key.setdefault(key(r), []).append(i)
    out = []
    for i, r in enumerate(rows):
        cands = [j for j in by_key.get(key(r, swap=True), []) if j != i]
        out.append(cands[0] if len(cands) == 1 else -1)
    return [j if j >= 0 and out[j] == i else -1 for i, j in enumerate(out)]
