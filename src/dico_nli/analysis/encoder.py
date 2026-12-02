"""DEV ANALYSIS ONLY, forbidden by Codabench rule 1 (joint decode variants).

Optional: fine-tune a small multilingual encoder (pair classification), train -> official dev.

    PYTHONPATH=src python -m dico_nli.analysis.encoder --track 1 --out results/encoder

Exploratory arm: dev only (no grouped CV), seeds differ in init/shuffle.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics as st
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .. import data
from ..evalutil import score
from ..models import swap_augment
from .baseline import load
from .decode import decode

CLASSES = sorted(data.LABELS)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def run(root, track, model_name, seed, epochs, lr, bs, out: Path):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr, _ = load(root, "train", track)
    dv, rev = load(root, "dev", track)
    t1, t2, y = swap_augment([r["text1"] for r in tr], [r["text2"] for r in tr], [r["label"] for r in tr])
    tok = AutoTokenizer.from_pretrained(model_name)
    dev_ = device()
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(CLASSES)).to(dev_)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(y) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    yi = torch.tensor([CLASSES.index(v) for v in y])

    def enc(a, b):
        return {k: v.to(dev_) for k, v in tok(a, b, padding=True, truncation=True, max_length=64, return_tensors="pt").items()}

    model.train()
    for _ in range(epochs):
        order = np.random.permutation(len(y))
        for i in range(0, len(y), bs):
            ix = order[i:i + bs]
            loss = model(**enc([t1[j] for j in ix], [t2[j] for j in ix]), labels=yi[ix].to(dev_)).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    model.eval()
    q1, q2 = [r["text1"] for r in dv], [r["text2"] for r in dv]
    with torch.no_grad():
        p = np.concatenate([torch.softmax(model(**enc(q1[i:i + 128], q2[i:i + 128])).logits, -1).cpu().numpy()
                            for i in range(0, len(dv), 128)])
    gold = data.split_path(root, "dev", track, "reference")
    res = {}
    for name, joint, struct in (("plain", False, False), ("joint", True, False), ("joint_struct", True, True)):
        pred = decode(p, CLASSES, rev, joint=joint, struct=struct)
        res[name] = score(root, gold, {r["instance_id"]: l for r, l in zip(dv, pred)})
        path = out / f"{name}_s{seed}" / f"dev_track{track}_predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["instance_id", "label"])
            w.writerows((r["instance_id"], l) for r, l in zip(dv, pred))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=data.DEFAULT_ROOT)
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--model", default="distilbert-base-multilingual-cased")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("results/encoder"))
    a = ap.parse_args()
    allres = [run(a.root, a.track, a.model, s, a.epochs, a.lr, a.bs, a.out) for s in a.seeds]
    for name in allres[0]:
        vals = {m: [r[name][m] for r in allres] for m in allres[0][name]}
        print(name, {m: f"{st.mean(v):.3f}±{st.stdev(v) if len(v) > 1 else 0:.3f}" for m, v in vals.items()})


if __name__ == "__main__":
    main()
