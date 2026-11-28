"""Baselines: constants and TF-IDF (word + char n-gram) + logistic regression."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import REVERSE


def swap_augment(t1: list[str], t2: list[str], y: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Add (t2, t1, REVERSE[y]) for every pair whose swap is not already present."""
    seen = set(zip(t1, t2))
    a, b, c = list(t1), list(t2), list(y)
    for x1, x2, lab in zip(t1, t2, y):
        if (x2, x1) not in seen:
            seen.add((x2, x1))
            a.append(x2); b.append(x1); c.append(REVERSE[lab])
    return a, b, c


def _overlap(t1: list[str], t2: list[str]) -> np.ndarray:
    rows = []
    for x, y in zip(t1, t2):
        a, b = set(x.lower().split()), set(y.lower().split())
        inter = len(a & b)
        rows.append([
            inter / max(len(a), 1), inter / max(len(b), 1), inter / max(len(a | b), 1),
            (len(a) - len(b)) / 5.0, float(a <= b), float(b <= a), float(x.lower() == y.lower()),
        ])
    return np.array(rows)


class TfidfLR:
    """Direction-aware features [word(t1), word(t2), char(t1), char(t2), overlap]."""

    def __init__(self, C: float = 10.0, seed: int = 0):
        self.word = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True,
                                   sublinear_tf=True, min_df=2)
        self.clf = LogisticRegression(C=C, max_iter=3000, random_state=seed)

    def _x(self, t1, t2):
        return sparse.hstack([self.word.transform(t1), self.word.transform(t2),
                              self.char.transform(t1), self.char.transform(t2),
                              sparse.csr_matrix(_overlap(t1, t2))]).tocsr()

    def fit(self, t1, t2, y):
        self.word.fit(list(t1) + list(t2)); self.char.fit(list(t1) + list(t2))
        self.clf.fit(self._x(t1, t2), y)
        return self

    @property
    def classes(self) -> list[str]:
        return list(self.clf.classes_)

    def predict_proba(self, t1, t2) -> np.ndarray:
        return self.clf.predict_proba(self._x(t1, t2))


def constant_proba(label: str, n: int, classes: list[str]) -> np.ndarray:
    p = np.full((n, len(classes)), 1e-6)
    p[:, classes.index(label)] = 1.0
    return p
