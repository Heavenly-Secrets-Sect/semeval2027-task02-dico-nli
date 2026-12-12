"""Probability files -> per-track submission (pure python; runs in the session AND locally, no model inference).

Layout of component probabilities (written by the test-time stage, one file per component x track x seed):
    <probs>/<component>/track<t>/s<seed>.csv     header: instance_id,p_BACKWARD_ENTAILMENT,p_EQUIVALENCE,p_FORWARD_ENTAILMENT,p_NEGATIVE_OTHER

Frozen rule (PROTOCOL 2026-12-12): per track, every member component = mean of its seed probabilities (a seed counts only if its
file covers exactly the track's test ids with finite probabilities); the system = equal-weight mean of its members; label = argmax
(ties -> first class in CLASSES order). A component is usable with >= min_seeds seeds. If a member is unusable, the first usable
fallback group is used instead (FALLBACK); if none is usable, any group whose components have >= 1 seed is used (DEGRADED); else the
track gets no file (any subset of tracks may be submitted). Nothing here looks at another track, ids order, or labels.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

CLASSES = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
PROB_HEADER = ["instance_id"] + [f"p_{c}" for c in CLASSES]


def write_probs(path: Path, ids: list[str], proba) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(PROB_HEADER)
        for i, p in zip(ids, proba):
            w.writerow([i] + [f"{float(x):.6f}" for x in p])
    tmp.replace(path)
    return path


def read_probs(path: Path) -> dict[str, list[float]]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        r = csv.reader(fh)
        head = next(r)
        if head != PROB_HEADER:
            raise ValueError(f"{path}: bad header {head}")
        out = {}
        for row in r:
            if row[0] in out:
                raise ValueError(f"{path}: duplicate id {row[0]}")
            out[row[0]] = [float(x) for x in row[1:]]
    return out


def argmax_label(p: list[float]) -> str:
    return CLASSES[max(range(len(CLASSES)), key=lambda k: (p[k], -k))]


def seed_files(roots: list[Path], component: str, track: int) -> dict[int, Path]:
    """seed -> file, over one or more probs roots (several session zips may be merged; a seed found twice is an error)."""
    out: dict[int, Path] = {}
    for root in roots:
        d = Path(root) / component / f"track{track}"
        for p in sorted(d.glob("s*.csv")):
            s = int(p.stem[1:])
            if s in out:
                raise ValueError(f"{component} track{track} seed {s} found twice: {out[s]} and {p}")
            out[s] = p
    return out


def load_component(roots: list[Path], component: str, track: int, ids: set[str], log=print) -> dict[int, dict[str, list[float]]]:
    good = {}
    for s, p in seed_files(roots, component, track).items():
        try:
            pr = read_probs(p)
        except Exception as e:  # noqa: BLE001
            log(f"DROP {component} track{track} s{s}: unreadable ({e})")
            continue
        if set(pr) != ids:
            log(f"DROP {component} track{track} s{s}: ids differ from the test file ({len(set(pr) - ids)} extra, {len(ids - set(pr))} missing)")
            continue
        if not all(len(v) == 4 and all(math.isfinite(x) for x in v) for v in pr.values()):
            log(f"DROP {component} track{track} s{s}: non-finite or malformed probabilities")
            continue
        good[s] = pr
    return good


def mean_probs(dicts: list[dict[str, list[float]]], ids: list[str]) -> dict[str, list[float]]:
    n = len(dicts)
    return {i: [sum(d[i][k] for d in dicts) / n for k in range(4)] for i in ids}


def choose_group(system: dict, have: dict[str, int], min_seeds: int) -> tuple[list[str] | None, str]:
    groups = [("system", system["members"])] + [(f"fallback{k + 1}", g) for k, g in enumerate(system["fallbacks"])]
    for tag, g in groups:
        if all(have.get(n, 0) >= min_seeds for n in g):
            return list(g), tag
    for tag, g in groups:
        if all(have.get(n, 0) >= 1 for n in g):
            return list(g), f"DEGRADED_{tag}"
    return None, "NONE"


def combine_track(cfg: dict, roots: list[Path], track: int, ids: list[str], log=print) -> dict | None:
    system = cfg["systems"][str(track)]
    idset = set(ids)
    if len(idset) != len(ids):
        raise ValueError(f"track{track}: duplicate test ids")
    names = sorted({n for g in [system["members"]] + system["fallbacks"] for n in g})
    loaded = {n: load_component(roots, n, track, idset, log) for n in names}
    have = {n: len(v) for n, v in loaded.items()}
    group, tag = choose_group(system, have, cfg["min_seeds"])
    if group is None:
        log(f"TRACK {track}: NO usable component ({have}); no prediction file")
        return None
    if tag != "system":
        log(f"FALLBACK track{track}: {tag} -> {group} (seeds available {have}, min {cfg['min_seeds']})")
    comp_means = {n: mean_probs([loaded[n][s] for s in sorted(loaded[n])], ids) for n in group}
    final = mean_probs(list(comp_means.values()), ids)
    labels = {i: argmax_label(final[i]) for i in ids}
    comp_labels = {n: {i: argmax_label(p[i]) for i in ids} for n, p in comp_means.items()}
    agree = {}
    ns = sorted(comp_labels)
    for a in range(len(ns)):
        for b in range(a + 1, len(ns)):
            agree[f"{ns[a]}~{ns[b]}"] = round(sum(comp_labels[ns[a]][i] == comp_labels[ns[b]][i] for i in ids) / len(ids), 4)
    dist = {c: sum(1 for v in labels.values() if v == c) for c in CLASSES}
    return dict(track=track, group=group, tag=tag, seeds={n: sorted(loaded[n]) for n in group}, seeds_available=have, n=len(ids),
                label_dist=dist, component_agreement=agree, labels=labels, proba=final)


def write_submission(path: Path, ids: list[str], labels: dict[str, str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["instance_id", "label"])
        for i in ids:
            w.writerow([i, labels[i]])
    tmp.replace(path)
    return path


MODEL_TEXT = {
    "mdeberta_plain": "mDeBERTa-v3-base (microsoft/mdeberta-v3-base) fine-tuned as a 4-way classifier over \"text1 [SEP] text2\" "
                      "(lr 2e-5, 4 epochs, batch 16 pairs, max length 64, training-only swap augmentation); predicted in fp32, one instance per forward pass",
    "qwen7b_lora": "Qwen2.5-7B-Instruct (Qwen/Qwen2.5-7B-Instruct), 4-bit nf4 QLoRA (r 16, alpha 32, all linear layers, lr 2e-4, 2 epochs), "
                   "classification from the logits of four answer letters at the end of one chat prompt holding the instance's two phrases",
    "latxa8b_lora": "Latxa-Llama-3.1-8B-Instruct (HiTZ/Latxa-Llama-3.1-8B-Instruct), 4-bit nf4 QLoRA with the same recipe and prompt as the Qwen model",
}
TRACK_NAME = {1: "Track 1 (English)", 2: "Track 2 (Spanish)", 3: "Track 3 (Basque)", 4: "Track 4 (Mixed)"}


def description(team: str, contact: str, results: dict[int, dict]) -> str:
    """description.txt for the FINAL phase (team, contact, system type, models/resources, instance independence)."""
    if not team.strip() or not contact.strip():
        raise ValueError("team and contact are required for description.txt")
    used = sorted({n for r in results.values() for n in r["group"]})
    lines = [f"Team: {team}", f"Contact: {contact}", "",
             "System type: open-weight models only; fine-tuned encoder-only classifier and QLoRA-fine-tuned decoder-only LLM classifiers; "
             "per-track probability-averaging ensemble (hybrid/ensemble). No commercial/API model, no retrieval, no prompt-only system.", "",
             "Per-track system (each component = 5 training seeds 42/123/2024/7/99, class probabilities averaged; final label = argmax):"]
    for t in sorted(results):
        r = results[t]
        seeds = ", ".join(f"{n} x{len(r['seeds'][n])}" for n in r["group"])
        how = "equal-weight average of " if len(r["group"]) > 1 else ""
        note = "" if r["tag"] == "system" else f" [pre-registered fallback: {r['tag']}]"
        lines.append(f"- {TRACK_NAME[t]}: {how}{' + '.join(r['group'])} ({seeds} seeds){note}")
    lines += ["", "Models:"] + [f"- {n}: {MODEL_TEXT[n]}" for n in used]
    lines += ["", "Training data: only the official DiCo-NLI final_data train + dev files of the same track (each track's models are "
              "trained on that track's data only). No PhrasIS, no copy of the source data, no other external labelled data. "
              "Pretrained weights as listed above.",
              "", "Independence (rule 1): every instance is predicted independently from its own two phrases only. No instance id, pair id, "
              "row order, file property, reversed counterpart, other test instance, or prediction of another track is used. "
              "LLM and encoder predictions are made one instance per forward pass (no batching across instances).",
              "", "Code: available to the organizers on request."]
    return "\n".join(lines) + "\n"
