"""DEV ANALYSIS ONLY, forbidden by Codabench rule 1 for any submission.

Joint decoding: pick compatible label pairs for an item and its reverse."""
from __future__ import annotations

import numpy as np

from ..data import LABELS, REVERSE

REVERSIBLE = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT")


def decode(proba: np.ndarray, classes: list[str], rev: list[int], *, joint: bool, struct: bool = False) -> list[str]:
    """proba[i, k] = P(classes[k] | row i); rev[i] = index of reverse row or -1 (mutual links).

    joint:  linked rows get the label a maximising log p_i(a) + log p_j(REVERSE[a]),
            so the pair is always label-compatible.
    struct: (needs joint) forbid NEGATIVE_OTHER on linked rows and force it on
            unlinked rows. Relies on the file layout, not on the text: UNVERIFIED
            for the hidden test files.
    """
    assert joint or not struct
    idx = {c: k for k, c in enumerate(classes)}
    logp = np.log(np.clip(proba, 1e-9, 1.0))
    pred = [classes[k] for k in proba.argmax(1)]
    if not joint:
        return pred
    for i, j in enumerate(rev):
        if j < 0:
            if struct:
                pred[i] = "NEGATIVE_OTHER"
        elif i < j:
            allowed = REVERSIBLE if struct else LABELS
            best = max(allowed, key=lambda a: logp[i, idx[a]] + logp[j, idx[REVERSE[a]]])
            pred[i], pred[j] = best, REVERSE[best]
    return pred
