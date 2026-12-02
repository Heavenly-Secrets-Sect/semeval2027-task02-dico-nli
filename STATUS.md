# STATUS: semeval2027-task02-dico-nli
Last updated: 2026-12-02. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 2: DiCo-NLI: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
- Platform: Codabench (dev phase competition 18038; register); CSV upload `instance_id,label`
- Data: GitHub ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI (final_data train/dev, trial_data, evaluation_functions); local copy in data/task-repo (gitignored). Train 3,042 per monolingual track, mixed 18,252; dev 660 / 3,960
- Metric: Weighted F1, SoftCons, HardCons (organizers' evaluation_functions). Select on wF1 and HardCons; SoftCons is gameable (constant EQUIVALENCE gets 1.0).
- Rules: Codabench 18038 rule 1: a prediction must depend on that instance alone. FORBIDDEN: instance/pair ids, row order, any file property, the link between an instance and its reversed counterpart (from the files or recovered by matching texts), predictions from one track to label another, manual labelling. Test files have opaque ids and no pair_id. LLMs and external resources allowed if documented; PhrasIS and copies of the source data are forbidden. The final ZIP needs description.txt; top teams may be asked for code.
- Dates: Development until 10 Jan 2027 06:59 GMT+7; final evaluation 10 Jan 07:00 to 1 Feb 06:59 GMT+7; paper in February (tentative). Submission limits are shown on the Codabench submission page.

## Current state
- Phase: Khởi động (C0 done; C1 code ready, not run)
- C0 done, but its layout shortcut and the link_reverses/joint-decode variants are FORBIDDEN by rule 1 for any submission; they now live in `src/dico_nli/analysis/` (dev analysis only) and tests/test_rule1.py asserts the submission code (`dico_nli.c1`, `c2_llm_lora`, data, models, evalutil) never imports them. Variant budget raised 8 -> 14 (PROTOCOL change log); C1 will use 5 (12/14 after C1).
- C1 built (2026-12-02), not run on Kaggle: stage `c1_encoder` (mDeBERTa-v3-base; arm B plain single pass with training-only swap augmentation + KL consistency loss, lambda sweep 0/0.1/0.5/1; arm A ANTI head behind `--arm anti`, rule-1 gray zone, CV only) and stage `c1_smoke`; C2 stage `c2_llm_lora` (Qwen2.5-7B 4-bit LoRA) is code + config only and refuses to start without C2_CONFIRM=1. 21 unit tests pass; local CPU smoke (2 steps, multilingual-e5-small) passes both arms. Estimated C1 cost ~4 GPU-h on 2xT4 (unmeasured; the smoke stage on Kaggle gives the first real timing).
- `kaggle-run.yml` still `STAGE=smoke`.
- Numbers: tfidf_lr grouped CV (by pair_id): EN wF1 .623 / Hard .649; ES .626 / .650; EU .583 / .615; Mixed .569 / .600. Dev EN wF1 .595 Hard .603 Soft .798. Organizer pilot (DeBERTa-v3-base, EN, other data): .75 / .79 Hard / .84 Soft. No C1 numbers yet.

## Next step
- Get approval, then run `c1_smoke` (release; checks fp16 + mDeBERTa on 2xT4, ~0.1 GPU-h), then `c1_encoder` (~4 GPU-h). After the run: `python3 -m dico_nli.c1.run --mode aggregate --out <unzipped>/c1 --runs-csv runs.csv`, add the C1 result to its card, apply the kill rule for arm A.
- Send docs/ORGANIZER_QUESTION.md (internal reversal under rule 1; submission limit). Not sent yet.

## Open questions and unverified items
- Whether internal reversal (arm A) counts as model-derived consistency; submission limits on the Codabench page. Until answered, arm A is never the submission path.
- Kaggle runtime of mDeBERTa fp16 (GPU-h is an estimate); `transformers`/`peft`/`bitsandbytes` versions are ranges, not pinned.
