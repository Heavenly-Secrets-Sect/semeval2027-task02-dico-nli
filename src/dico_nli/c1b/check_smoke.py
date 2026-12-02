"""Smoke-gate output check: the smoke job json and OOF csv exist and have the expected format. Exit non-zero otherwise."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CLASSES = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]


def check(d: Path) -> list[str]:
    errs = []
    jobs = sorted((d / "jobs").glob("*/t*.json"))
    if not jobs:
        return [f"no smoke job json under {d}/jobs"]
    for j in jobs:
        rec = json.loads(j.read_text())
        for m in ("weighted_f1", "hard_cons", "soft_cons"):
            v = rec.get("scores", {}).get(m)
            if not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                errs.append(f"{j.name}: bad {m}={v!r}")
    oofs = sorted((d / "oof").rglob("*.csv"))
    if not oofs:
        errs.append("no oof csv")
    for o in oofs:
        rows = list(csv.reader(o.open(encoding="utf-8")))
        if rows[0] != ["instance_id", "label"] + [f"p_{c}" for c in CLASSES] or len(rows) < 2:
            errs.append(f"{o.name}: bad header or empty")
        elif any(r[1] not in CLASSES for r in rows[1:]):
            errs.append(f"{o.name}: unknown label")
    return errs


if __name__ == "__main__":
    e = check(Path(sys.argv[1]))
    for x in e:
        print("SMOKE CHECK:", x, file=sys.stderr)
    sys.exit(1 if e else 0)
