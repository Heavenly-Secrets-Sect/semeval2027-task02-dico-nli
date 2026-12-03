# semeval2027-task02-dico-nli

System for **SemEval-2027 Task 2: DiCo-NLI** (directional-consistent fine-grained NLI; labels EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER; tracks English, Spanish, Basque, Mixed).

- Task page: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
- Protocol, cycles and runs: see `PROTOCOL.md`, `cycles.md`, `runs.csv`
- Run on Kaggle: publish a release (pre-release = dry run only); see `kaggle-run.yml` (`STAGE=smoke` now). Stages in `run_kaggle.sh`: `smoke`, `baseline` (CPU baseline), `c1_smoke`, `c1_encoder`, `c1b_night` (encoder comparison, plain head, 3 sessions), `c2_llm_lora` (LoRA LLM classifier, 3 per-track sessions; approved 2026-12-03, still refuses to start without `C2_CONFIRM=1`)

Task data is not in this repo (public repo, data git-ignored). Clone the organizers' repo into `data/task-repo`:
`git clone --depth 1 https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI data/task-repo`
Training on PhrasIS is prohibited by the task rules; only `final_data/` is used.

## Usage

```bash
# all baselines: grouped CV (3 seeds) + official dev, writes results/baseline/{summary.json,dev_predictions/<variant>/dev_track<N>_predictions.csv}
PYTHONPATH=src python3 -m dico_nli.analysis.baseline --out results/baseline --runs-csv runs.csv   # ~15 min on CPU
# optional encoder arm (dev only, MPS/CUDA), one track
PYTHONPATH=src python3 -m dico_nli.analysis.encoder --track 1
# validate a prediction file with the official scorer
(cd data/task-repo && python3 -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv \
   --predictions ../../results/baseline/dev_predictions/tfidf_lr/dev_track1_predictions.csv --output-dir /tmp/sc)
python3 -m pytest -q        # or: PYTHONPATH=src python3 -m unittest discover -s tests
```

Prediction files are `instance_id,label` CSVs. Each pair and its reverse share `pair_id` and have swapped texts (and languages); `dico_nli.analysis.links.link_reverses` (dev analysis only) rebuilds the link from the inputs (it reproduces the official `reverse_pair_id` on all 8 train/dev files). NEGATIVE_OTHER items have no reverse in the file.

## Rule 1 and code layout

Codabench rule 1: a prediction for an instance must depend on that instance alone (its two phrases and languages). Not allowed: ids, row order, file properties, the link between an instance and its reversed counterpart (from the files or by matching texts), cross-track predictions. The test files have opaque ids, no `pair_id`, and some unscored instances.

- `src/dico_nli/analysis/` is **dev analysis only, forbidden by rule 1**: `link_reverses`, joint decode, the layout rule and the C0 baselines that use them. Nothing in the submission path imports it; `tests/test_rule1.py` checks this (static imports and a fresh-interpreter import).
- Submission-side code: `dico_nli.c1` (encoder arms), `dico_nli.c2_llm_lora`, `data`, `models`, `evalutil`. Pair links are used in training only (swap augmentation, consistency loss between the two orders of a training pair).

## C1: mDeBERTa arms (code ready, not yet run on Kaggle)

```bash
pip install -r requirements-c1.txt                      # inside the Kaggle stage; torch is preinstalled
# local smoke (CPU, tiny multilingual model, 2 optimizer steps, 1 fold)
HF_HUB_OFFLINE=1 PYTHONPATH=src python3 -m dico_nli.c1.run --smoke --allow-cpu --device cpu \
    --model intfloat/multilingual-e5-small --arm plain --lambdas 0.5 --out results/c1_smoke
PYTHONPATH=src python3 -m dico_nli.c1.run --smoke --allow-cpu --device cpu --model intfloat/multilingual-e5-small --arm anti --out results/c1_smoke
PYTHONPATH=src python3 -m dico_nli.c1.run --mode aggregate --out results/c1_smoke
# Kaggle (2xT4, fp16): STAGE=c1_smoke, then STAGE=c1_encoder bash run_kaggle.sh <session>   (one worker per GPU, resume-safe per fold)
```

- **Arm B (default, `--arm plain`)**: single pass `g(a,b)` -> 4 logits. Training only: swap augmentation (each training pair is seen in both orders) and `lambda * KL(P(f(a,b)) || permute(P(f(b,a))))` between the two orders of a training pair; lambda in {0, 0.1, 0.5, 1}, chosen on EN CV by wF1 + HardCons.
- **Arm A (`--arm anti`) — PENDING ORGANIZER RULING, rule-1 gray zone.** The model encodes the instance's own two phrases in both orders with shared weights, `s = g(a,b)+g(b,a)`, `d = g(a,b)-g(b,a)`; EQUIVALENCE and NEGATIVE_OTHER come from an MLP on `s`, FORWARD = `w.d`, BACKWARD = `-w.d` (tied), so consistency holds by construction. It reverses internally at inference using only the instance's own text, no ids, row order or other instances, but we do not know whether the organizers count that as model-derived consistency. It is a CV experiment only and never the default submission path. Question: `docs/ORGANIZER_QUESTION.md` (not sent). Kill rule: drop A if its CV HardCons beats plain mDeBERTa by less than 0.02.
- Protocol: 5-fold grouped CV (by `pair_id`) on train+dev x seeds 42/123/2024 (Mixed: 42), plus train -> official dev; lr 2e-5, 4 epochs, fp16. Outputs in the result zip: `c1/oof/<arm>/track<N>/s<seed>_f<fold>.csv` (OOF predictions + class probabilities), `c1/jobs/*` (per-fold scores), `c1/summary.json` (wF1 / HardCons / SoftCons per track and arm, kill rule), `c1/runs_rows.csv` (rows for `runs.csv`; append with `--mode aggregate --runs-csv runs.csv`).
- **C2** (`src/dico_nli/c2_llm_lora.py`, `configs/c2_llm_lora_qwen25_7b.json`): Qwen2.5-7B-Instruct, 4-bit, LoRA r=16 alpha=32 on all linear layers, single-pass prompt classification. Prepared only; not run.

## Results (C0 baselines; mean±SD over 3 CV seeds; official scorer)

| Track | Arm | CV wF1 | CV HardCons | CV SoftCons | Dev wF1 / Hard / Soft |
|---|---|---|---|---|---|
| EN | const. EQUIVALENCE | .110 | .313 | 1.000 | .110 / .314 / 1.000 |
| EN | TF-IDF+LR (text only) | .623±.003 | .649±.006 | .825±.013 | .595 / .603 / .798 |
| EN | + swap + joint + layout rule* (FORBIDDEN by rule 1, dev analysis) | .781±.003 | .740±.003 | 1.000 | .753 / .708 / 1.000 |
| ES | TF-IDF+LR (text only) | .626±.003 | .650±.003 | .832±.004 | .579 / .614 / .830 |
| EU | TF-IDF+LR (text only) | .583±.002 | .615±.006 | .825±.003 | .573 / .607 / .805 |
| Mixed | TF-IDF+LR (text only) | .569±.001 | .600±.004 | .817±.005 | .549 / .581 / .825 |

\* layout rule: linked rows never NEGATIVE_OTHER, unlinked rows always NEGATIVE_OTHER. It uses file structure, not text; unverified for the hidden test files. Full table: `results/baseline/summary.json` (regenerate) and `runs.csv`.
