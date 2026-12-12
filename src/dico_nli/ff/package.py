"""Local packaging + validation of Codabench 18038 ZIPs (pure python + the organizers' evaluation_functions; NO model inference).

    # Development phase (format check now): the c3-r3 final_dry predictions (mDeBERTa plain, fit seed 4200, blind batch-1 path)
    PYTHONPATH=src python3 -m dico_nli.ff.package dev-c3r3 \
        --zip runs_inbox/semeval2027-task02-dico-nli/c3-r3-s1-7/s1-v4/c3_round_s1.zip --out results/submissions/dev_task02_c3r3.zip

    # Final phase: from one or more ff_test result zips/dirs (probabilities are re-ensembled here and must equal the session's files)
    PYTHONPATH=src python3 -m dico_nli.ff.package final --from runs_inbox/.../ff_test_s1.zip --contact <email> \
        --out results/submissions/final_task02.zip [--team "Annie&Leon"] [--test-dir <dir with the official test csvs>]

Format (SUBMISSIONS.md, Codabench 18038): one ZIP, files at the root only, `track<N>_predictions.csv` (any subset of tracks), header
exactly `instance_id,label`, one row per test instance, the four official labels; the FINAL ZIP also holds `description.txt`, the
development ZIP holds prediction files only. Checked with the organizers' reader + validator and an `unzip -Z1` listing.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .. import data
from . import ensemble, plan

PRED_NAME = "track{t}_predictions.csv"
NAME_RE = re.compile(r"^track[1-4]_predictions\.csv$")


def _official(root: Path):
    data.use_official_scorer(root)
    from evaluation_functions import io, validation
    from evaluation_functions.schemas import GoldInstance
    return io, validation, GoldInstance


def check_csv(root: Path, path: Path, ids: list[str] | None = None, reference: Path | None = None) -> dict:
    """Header exactly `instance_id,label` (byte check), organizers' reader, and the organizers' validator against `reference`
    (dev) or against the test ids (one prediction per id, no duplicates, no unknown ids). Raises on any problem."""
    io, validation, GoldInstance = _official(root)
    raw = Path(path).read_bytes()
    first = raw.split(b"\n", 1)[0].rstrip(b"\r")
    if first != b"instance_id,label":
        raise ValueError(f"{path}: header {first!r} != b'instance_id,label'")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{path}: UTF-8 BOM")
    preds = io.read_prediction_file(path)
    if reference is not None:
        gold = {g.instance_id: g for g in io.read_reference_file(reference)}
    else:
        if ids is None:
            raise ValueError("need ids or a reference")
        gold = {i: GoldInstance(instance_id=i, pair_id=i, label="NEGATIVE_OTHER") for i in ids}
    labels = validation.validate_prediction_records(preds, gold)
    dist = {c: sum(1 for v in labels.values() if v == c) for c in ensemble.CLASSES}
    return dict(file=Path(path).name, rows=len(labels), label_dist=dist)


def build_zip(files: list[Path], out: Path, description: str | None = None) -> list[str]:
    """`zip -j` equivalent: every file at the root under its base name, nothing else; returns the member listing (`unzip -Z1`)."""
    names = [Path(f).name for f in files]
    bad = [n for n in names if not NAME_RE.match(n)]
    if bad or len(set(names)) != len(names) or not names:
        raise ValueError(f"bad prediction file names {names}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files, key=lambda p: Path(p).name):
            z.write(f, Path(f).name)
        if description is not None:
            z.writestr("description.txt", description)
    tmp.replace(out)
    listing = list_zip(out)
    expect = sorted(names + (["description.txt"] if description is not None else []))
    if sorted(listing) != expect:
        raise ValueError(f"zip members {listing} != {expect}")
    return listing


def list_zip(path: Path) -> list[str]:
    """Member names; cross-checked with `unzip -Z1` when the tool exists. No folders, no hidden files allowed."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    if shutil.which("unzip"):
        z1 = subprocess.run(["unzip", "-Z1", str(path)], capture_output=True, text=True, check=True).stdout.split()
        if sorted(z1) != sorted(names):
            raise ValueError(f"unzip -Z1 {z1} != zipfile {names}")
    for n in names:
        if "/" in n or n.startswith(".") or "__MACOSX" in n:
            raise ValueError(f"zip member {n!r} is not a root file")
    return names


# ------------------------------------------------------------------ development phase: c3-r3 final_dry predictions
def dev_c3r3(src_zip: Path, root: Path, out: Path) -> dict:
    from ..evalutil import score
    work = Path(tempfile.mkdtemp(prefix="dico_dev_"))
    try:
        files, report = [], {}
        with zipfile.ZipFile(src_zip) as z:
            for t in plan.TRACKS:
                dst = work / PRED_NAME.format(t=t)
                dst.write_bytes(z.read(f"c3/final_dry/track{t}/submission.csv"))
                ref = data.split_path(root, "dev", t, "reference")
                rep = check_csv(root, dst, reference=ref)
                pred = {r["instance_id"]: r["label"] for r in data.read_rows(dst)}
                rep["scores"] = {k: round(v, 4) for k, v in score(root, ref, pred).items()}
                tmpl = [r["instance_id"] for r in data.read_rows(data.split_path(root, "dev", t, "submission_template"))]
                if set(tmpl) != set(pred) or len(tmpl) != len(pred):
                    raise ValueError(f"track{t}: ids differ from the official submission template")
                report[t] = rep
                files.append(dst)
        listing = build_zip(files, out, description=None)  # development ZIP: prediction files only
        res = dict(zip=str(out), members=listing, tracks=report)
        print(json.dumps(res, indent=2))
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ final phase: ff_test outputs
def _materialise(srcs: list[Path], tmp: Path) -> list[Path]:
    """Each source (result zip or directory) -> a directory holding ff_test/."""
    out = []
    for k, s in enumerate(srcs):
        s = Path(s)
        if s.is_dir():
            d = s
        else:
            d = tmp / f"src{k}"
            with zipfile.ZipFile(s) as z:
                for n in z.namelist():
                    if n.startswith("ff_test/") and ".." not in n.split("/"):
                        z.extract(n, d)
        if not (d / "ff_test").is_dir():
            raise ValueError(f"{s}: no ff_test/ folder")
        out.append(d / "ff_test")
    return out


def read_ids(path: Path) -> list[str]:
    ids = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    return ids


def final(srcs: list[Path], root: Path, out: Path, team: str, contact: str, cfg: dict, test_dir: Path | None = None) -> dict:
    from . import testdata
    tmp = Path(tempfile.mkdtemp(prefix="dico_final_"))
    try:
        dirs = _materialise(srcs, tmp)
        stage = tmp / "stage"; stage.mkdir()
        roots = [d / "probs" for d in dirs if (d / "probs").is_dir()]
        official = testdata.find_inputs(test_dir) if test_dir else {}
        results, files, report = {}, [], {}
        for t in plan.TRACKS:
            idfiles = [d / "test_ids" / f"track{t}.txt" for d in dirs if (d / "test_ids" / f"track{t}.txt").exists()]
            if not idfiles:
                print(f"track{t}: no test ids in the session outputs; skipped")
                continue
            ids = read_ids(idfiles[0])
            for f in idfiles[1:]:
                if read_ids(f) != ids:
                    raise ValueError(f"track{t}: test ids differ between sessions")
            if t in official:
                o = [r["instance_id"] for r in testdata.read_input(official[t]["input"])]
                if o != ids:
                    raise ValueError(f"track{t}: session ids differ from the official test file {official[t]['input']}")
            r = ensemble.combine_track(cfg, roots, t, ids)
            if r is None:
                continue
            dst = ensemble.write_submission(stage / PRED_NAME.format(t=t), ids, r["labels"])
            if len(dirs) == 1:  # one session: its own file must be byte-identical to the re-derivation (several sessions
                sf = dirs[0] / "submission" / PRED_NAME.format(t=t)  # = CPU fallback split: each saw only its own components)
                if sf.exists() and sf.read_bytes() != dst.read_bytes():
                    raise ValueError(f"track{t}: {sf} differs from the local re-ensemble")
            report[t] = dict(check_csv(root, dst, ids=ids), group=r["group"], tag=r["tag"], seeds=r["seeds"], component_agreement=r["component_agreement"])
            results[t] = r
            files.append(dst)
        if not files:
            raise ValueError("no track could be packaged")
        desc = ensemble.description(team, contact, results)
        listing = build_zip(files, out, description=desc)
        res = dict(zip=str(out), members=listing, tracks=report)
        print(json.dumps(res, indent=2))
        print("---- description.txt ----\n" + desc)
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev-c3r3")
    d.add_argument("--zip", type=Path, required=True)
    d.add_argument("--out", type=Path, default=Path("results/submissions/dev_task02_c3r3.zip"))
    d.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    f = sub.add_parser("final")
    f.add_argument("--from", dest="srcs", type=Path, nargs="+", required=True)
    f.add_argument("--out", type=Path, default=Path("results/submissions/final_task02.zip"))
    f.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    f.add_argument("--team", default="Annie&Leon")
    f.add_argument("--contact", required=True, help="contact e-mail for description.txt (never committed)")
    f.add_argument("--test-dir", type=Path)
    f.add_argument("--config", type=Path, default=plan.CONFIG)
    a = ap.parse_args(argv)
    if a.cmd == "dev-c3r3":
        dev_c3r3(a.zip, a.root, a.out)
    else:
        final(a.srcs, a.root, a.out, a.team, a.contact, plan.load(a.config), a.test_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
