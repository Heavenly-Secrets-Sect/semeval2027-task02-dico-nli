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
- Phase: Khởi động (C0 done)
- C0 done, but its layout shortcut (pairs with a reverse are never NEGATIVE_OTHER) and the link_reverses/joint-decode variants are FORBIDDEN by rule 1 for any submission (test has no pair_id); keep them only as a documented analysis of dev. Swap-augmentation lowered CV. Variant budget 7/8 used.
- Numbers: tfidf_lr grouped CV (by pair_id): EN wF1 .623 / Hard .649; ES .626 / .650; EU .583 / .615; Mixed .569 / .600. Dev EN wF1 .595 Hard .603 Soft .798. Organizer pilot (DeBERTa-v3-base, EN, other data): .75 / .79 Hard / .84 Soft.

## Next step
- Drop the layout-based variants from any submission candidate. C1: fine-tune XLM-R-base/mDeBERTa on single instances (EN/ES/EU), 3 seeds x 5 folds, ~2 GPU-h (needs approval and a raised variant budget logged in PROTOCOL.md). Ask the organizers whether a model that reverses an instance internally counts as "model-derived consistency".

## Open questions and unverified items
- Whether internal reversal counts as model-derived consistency; submission limits on the Codabench page.
