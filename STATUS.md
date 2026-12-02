# STATUS: semeval2027-task02-dico-nli
Last updated: 2026-12-03. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 2: DiCo-NLI: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
- Platform: Codabench (dev phase competition 18038; register); CSV upload `instance_id,label`
- Data: GitHub ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI (final_data train/dev, trial_data, evaluation_functions); local copy in data/task-repo (gitignored). Train 3,042 per monolingual track, mixed 18,252; dev 660 / 3,960
- Metric: Weighted F1, SoftCons, HardCons (organizers' evaluation_functions). Select on wF1 and HardCons; SoftCons is gameable (constant EQUIVALENCE gets 1.0).
- Rules: Codabench 18038 rule 1: a prediction must depend on that instance alone. FORBIDDEN: instance/pair ids, row order, any file property, the link between an instance and its reversed counterpart (from the files or recovered by matching texts), predictions from one track to label another, manual labelling. Test files have opaque ids and no pair_id. LLMs and external resources allowed if documented; PhrasIS and copies of the source data are forbidden. The final ZIP needs description.txt; top teams may be asked for code.
- Dates: Development until 10 Jan 2027 06:59 GMT+7; final evaluation 10 Jan 07:00 to 1 Feb 06:59 GMT+7; paper in February (tentative). Submission limits are shown on the Codabench submission page.

## Current state
- Phase: Khởi động (C0 and C1 done; C1b code ready, not released)
- C0 done, but its layout shortcut and the link_reverses/joint-decode variants are FORBIDDEN by rule 1 for any submission; they now live in `src/dico_nli/analysis/` (dev analysis only) and tests/test_rule1.py asserts the submission code (`dico_nli.c1`, `c2_llm_lora`, data, models, evalutil) never imports them. Variant budget raised 8 -> 14 (PROTOCOL change log); C1 will use 5 (12/14 after C1).
- C1 ran (release c1-encoder-001, Kaggle 2xT4, ~0.47 GPU-h per job, ~6.2 GPU-h summed in runs.csv): stage `c1_encoder`, mDeBERTa-v3-base, variants plain (lambda 0, 0.1, 0.5, 1 on EN; lambda 0 on ES/EU/Mixed) and anti (all tracks); 5-fold grouped CV x seeds 42/123/2024 (Mixed seed 42) plus official dev fit. Rows are in runs.csv, result card in cycles.md. lambda* = 0 (training-only consistency loss gave no gain). Kill rule A not triggered. C2 `c2_llm_lora` (Qwen2.5-7B 4-bit LoRA) stays code + config only (refuses to start without C2_CONFIRM=1); owner prefers BERT-based models, so it is a comparison only.
- `kaggle-run.yml` still `STAGE=smoke`.
- Numbers (grouped CV mean±SD | official dev; wF1 / HardCons / SoftCons): plain lambda 0: EN .774±.009/.749±.014/.816±.010 | .778/.747/.805; ES .750/.712/.793 | .738/.699/.780; EU .707/.663/.767 | .738/.690/.752; Mixed .759/.772/.862 | .744/.743/.830. ANTI (rule-1 GRAY ZONE): EN .805±.002/.824±.004/.898±.004 | .821/.838/.901; ES .778/.796/.895 | .776/.803/.893; EU .727/.739/.866 | .748/.767/.872; Mixed .759/.791/.901 | .750/.785/.889. HardCons gain ANTI over plain: EN +.075, ES +.085, EU +.076, Mixed +.019 (mean EN/ES/EU +.0785 vs margin .02). Lambda 0.1/0.5/1 on EN: wF1 .774/.767/.761, Hard .748/.745/.740. C0 tfidf_lr: EN wF1 .623 / Hard .649 (dev EN .595/.603). Organizer pilot (DeBERTa-v3-base, EN, other data): .75 / .79 Hard / .84 Soft. Caveats: seeds only change folds and initialisation so SDs understate uncertainty; no paired test yet; the plain arm is the rule-1-safe candidate, ANTI is not submittable until the organizers rule.

## Next step
- C1b (prepared 2026-12-03, NOT run, needs release + approval of variant budget 14 -> 16): `STAGE=c1b_night`, 3 sessions (1 xlmr_large, 2 e5_large, 3 mdeberta 5-seed reference + LaBSE + BERTeus EU-only + Mixed), plain head only, 5 seeds, kill rule in cycles.md. `kaggle-run.yml` already points to it. GPU-h and job times are extrapolated (UNVERIFIED). After the zips return: run `dico_nli.analysis.paired_dev` offline over all four model dirs; if nothing beats mDeBERTa by > 1 seed SD on wF1 and HardCons, park encoder swapping and go to c2_llm_lora.
- Send the organizer question in docs/ORGANIZER_QUESTION.md (internal reversal under rule 1; submission limit). Not sent yet.

## Open questions and unverified items
- Whether internal reversal (arm A) counts as model-derived consistency; submission limits on the Codabench page. Until answered, arm A is never the submission path.
- Kaggle runtime of mDeBERTa fp16 (GPU-h is an estimate); `transformers`/`peft`/`bitsandbytes` versions are ranges, not pinned.

## Rule-1 note on c1b (checker, 2026-12-03)
`RobustFitter` (src/dico_nli/c1b/run.py) retries at half lr when the whole evaluated set is predicted as one class. This is label-free and only used for CV/dev analysis, but it lets the test-set prediction distribution pick the model. Before any c1b model feeds a submission, decide the retry on a held-out training split instead (or drop it). Not covered by tests/test_rule1.py.
