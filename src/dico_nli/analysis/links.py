"""DEV ANALYSIS ONLY, forbidden by Codabench rule 1 for any submission.

Rebuilds the link between an instance and its reversed counterpart (pair_id + swapped texts).
Rule 1: a prediction must depend on that instance alone; the link between an instance and its
reverse, from the files or recovered by matching texts, must never reach a submission pipeline.
Use it only to analyse train/dev data. tests/test_rule1.py asserts the submission path never imports it.
"""
from __future__ import annotations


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
