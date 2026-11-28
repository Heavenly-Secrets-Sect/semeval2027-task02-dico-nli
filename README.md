# semeval2027-task02-dico-nli

System for **SemEval-2027 Task 2: DiCo-NLI** (directional-consistent fine-grained NLI; labels EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER; tracks English, Spanish, Basque, Mixed).

- Task page: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
- Protocol, cycles and runs: see `PROTOCOL.md`, `cycles.md`, `runs.csv`
- Run on Kaggle: publish a release (pre-release = dry run only); see `kaggle-run.yml` (`STAGE=smoke` now; `STAGE=baseline` is the CPU baseline stage)

Task data is not in this repo (public repo, data git-ignored). Clone the organizers' repo into `data/task-repo`:
`git clone --depth 1 https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI data/task-repo`
Training on PhrasIS is prohibited by the task rules; only `final_data/` is used.

## Usage

```bash
# all baselines: grouped CV (3 seeds) + official dev, writes results/baseline/{summary.json,dev_predictions/<variant>/dev_track<N>_predictions.csv}
PYTHONPATH=src python3 -m dico_nli.baseline --out results/baseline --runs-csv runs.csv   # ~15 min on CPU
# optional encoder arm (dev only, MPS/CUDA), one track
PYTHONPATH=src python3 -m dico_nli.encoder --track 1
# validate a prediction file with the official scorer
(cd data/task-repo && python3 -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv \
   --predictions ../../results/baseline/dev_predictions/tfidf_lr/dev_track1_predictions.csv --output-dir /tmp/sc)
python3 -m pytest -q        # or: PYTHONPATH=src python3 -m unittest discover -s tests
```

Prediction files are `instance_id,label` CSVs. Each pair and its reverse share `pair_id` and have swapped texts (and languages); `dico_nli.data.link_reverses` rebuilds the link from the inputs (it reproduces the official `reverse_pair_id` on all 8 train/dev files). NEGATIVE_OTHER items have no reverse in the file.

## Results (C0 baselines; mean±SD over 3 CV seeds; official scorer)

| Track | Arm | CV wF1 | CV HardCons | CV SoftCons | Dev wF1 / Hard / Soft |
|---|---|---|---|---|---|
| EN | const. EQUIVALENCE | .110 | .313 | 1.000 | .110 / .314 / 1.000 |
| EN | TF-IDF+LR (text only) | .623±.003 | .649±.006 | .825±.013 | .595 / .603 / .798 |
| EN | + swap + joint + layout rule* | .781±.003 | .740±.003 | 1.000 | .753 / .708 / 1.000 |
| ES | TF-IDF+LR (text only) | .626±.003 | .650±.003 | .832±.004 | .579 / .614 / .830 |
| EU | TF-IDF+LR (text only) | .583±.002 | .615±.006 | .825±.003 | .573 / .607 / .805 |
| Mixed | TF-IDF+LR (text only) | .569±.001 | .600±.004 | .817±.005 | .549 / .581 / .825 |

\* layout rule: linked rows never NEGATIVE_OTHER, unlinked rows always NEGATIVE_OTHER. It uses file structure, not text; unverified for the hidden test files. Full table: `results/baseline/summary.json` (regenerate) and `runs.csv`.
