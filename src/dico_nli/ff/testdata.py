"""Where the test-time stage finds the official test files (pure python except the optional HF download).

FF_TEST_SOURCE (run line / environment of the ff_test session):
  hf        (default) PRIVATE HF dataset FF_TEST_HF_REPO (default: config test_hf_repo = kietnt0603/semeval2027-task02-dico-nli-test):
            the owner uploads the organizers' test CSVs unchanged (any folder depth, original names) on release day.
  repo      the public task repo clone, folder final_data/test/ (if the organizers publish the test files there).
  dir       FF_TEST_DIR = a local folder holding the CSVs (Modal/Colab fallback, local checks).
  rehearsal a BLIND copy of the official dev set (opaque ids, shuffled rows, only the test columns) -> exercises the whole path
            before the release (scores are meaningless: dev is in the final-fit training data).
Discovery: every *.csv whose header has instance_id, text1, text2 is a test INPUT; its track = the digit in `track<N>` of the file
name; exactly one input per track (else the session fails). A file with header exactly instance_id,label is a submission TEMPLATE
for that track; if present its id set must equal the input's. Only TEST_FIELDS are ever read into the predictor (c3.final).
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

from ..c3.final import TEST_FIELDS, make_blind, read_test_rows

TRACK_RE = re.compile(r"track[_\-]?([1-4])", re.I)


def _header(p: Path) -> list[str]:
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return [h.strip() for h in next(csv.reader(fh), [])]


def find_inputs(d: Path) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for p in sorted(Path(d).rglob("*.csv")):
        if any(part.startswith(".") for part in p.relative_to(d).parts):
            continue
        m = TRACK_RE.search(p.name)
        if not m:
            continue
        t, h = int(m.group(1)), _header(p)
        slot = found.setdefault(t, {"input": None, "template": None})
        if {"instance_id", "text1", "text2"} <= set(h):
            if "label" in h and "reference" in p.name.lower():
                continue  # a gold file is never an input
            if slot["input"] is not None:
                raise SystemExit(f"track{t}: two test input files: {slot['input']} and {p}")
            slot["input"] = p
        elif h == ["instance_id", "label"]:
            slot["template"] = p
    out = {t: v for t, v in found.items() if v["input"] is not None}
    for t, v in out.items():
        if v["template"] is not None:
            a = {r["instance_id"] for r in read_input(v["input"])}
            with v["template"].open(encoding="utf-8-sig", newline="") as fh:
                b = {r["instance_id"] for r in csv.DictReader(fh)}
            if a != b:
                raise SystemExit(f"track{t}: template ids != input ids ({v['template']} vs {v['input']})")
    return out


def read_input(p: Path) -> list[dict]:
    rows = read_test_rows(Path(p))
    ids = [r["instance_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{p}: duplicate instance ids")
    if any(not r["instance_id"] for r in rows):
        raise SystemExit(f"{p}: empty instance_id")
    bad = sum(1 for r in rows if r["text1"] == "" or r["text2"] == "")
    if bad:
        print(f"WARNING {p}: {bad} rows with an empty phrase (predicted anyway)", flush=True)
    return rows


def rehearsal_inputs(root: Path, dest: Path, seed: int = 20270110) -> dict[int, dict]:
    """Blind copies of the official dev files (opaque ids, shuffled, TEST_FIELDS only) + the id map for scoring them."""
    from .. import data
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in (1, 2, 3, 4):
        rows = data.read_rows(data.split_path(root, "dev", t))
        blind, back = make_blind(rows, seed + t)
        p = dest / f"rehearsal_track{t}_test.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(TEST_FIELDS))
            w.writeheader(); w.writerows(blind)
        (dest / f"rehearsal_track{t}_idmap.csv").write_text("blind_id,dev_id\n" + "".join(f"{k},{v}\n" for k, v in back.items()))
        out[t] = {"input": p, "template": None, "idmap": back}
    return out


def fetch(source: str, cfg: dict, root: Path, dest: Path) -> dict[int, dict]:
    """Bring the test inputs to `dest` (outside $WORK: test data never enters the result zip) and discover them."""
    dest.mkdir(parents=True, exist_ok=True)
    if source == "rehearsal":
        return rehearsal_inputs(root, dest)
    if source == "hf":
        from . import hub
        repo = os.environ.get("FF_TEST_HF_REPO") or cfg["test_hf_repo"]
        hub.download_dataset(repo, dest)
        return find_inputs(dest)
    if source == "repo":
        return find_inputs(root / "final_data" / "test")
    if source == "dir":
        d = os.environ.get("FF_TEST_DIR")
        if not d:
            raise SystemExit("FF_TEST_SOURCE=dir needs FF_TEST_DIR")
        return find_inputs(Path(d))
    raise SystemExit(f"unknown FF_TEST_SOURCE {source!r} (hf | repo | dir | rehearsal)")
