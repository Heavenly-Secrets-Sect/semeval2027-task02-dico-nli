"""Training units: one per ordered pair together with its reversed counterpart (TRAINING ONLY).

Pair links are used here to build training batches and losses (swap augmentation, consistency
loss). They are never available to, or used by, prediction code.
"""
from __future__ import annotations

from ..data import REVERSE


def training_units(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    """(text1, text2, label) units: a linked pair (i, j) yields one unit (its reverse view is REVERSE[label]);
    a row with no reverse in the file (NEGATIVE_OTHER) yields one unit whose reverse view is synthesised by swapping.
    """
    def key(r, swap=False):
        t1, t2, l1, l2 = r["text1"], r["text2"], r.get("text1_lang", ""), r.get("text2_lang", "")
        return (r["pair_id"], t2, t1, l2, l1) if swap else (r["pair_id"], t1, t2, l1, l2)

    index: dict[tuple, int] = {}
    for i, r in enumerate(rows):
        index.setdefault(key(r), i)
    units, seen = [], set()
    for i, r in enumerate(rows):
        if i in seen:
            continue
        j = index.get(key(r, swap=True))
        if j is not None and j != i and j not in seen:
            seen.add(j)
        units.append((r["text1"], r["text2"], r["label"]))
        seen.add(i)
    return units


def flip(unit: tuple[str, str, str]) -> tuple[str, str, str]:
    a, b, y = unit
    return b, a, REVERSE[y]
