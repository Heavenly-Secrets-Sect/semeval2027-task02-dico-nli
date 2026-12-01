# STATUS: semeval2027-task02-dico-nli
Last updated: 2026-12-02. Update this file at the end of every working session.

## Task
- SemEval-2027 Task 2: DiCo-NLI: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
- Platform: Codabench (dev phase competition 18038; register); CSV upload `instance_id,label`
- Data: GitHub ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI (final_data train/dev, trial_data, evaluation_functions); local copy in data/task-repo (gitignored). Train 3,042 per monolingual track, mixed 18,252; dev 660 / 3,960
- Metric: Weighted F1, SoftCons, HardCons (organizers' evaluation_functions). Select on wF1 and HardCons; SoftCons is gameable (constant EQUIVALENCE gets 1.0).
- Rules: LLMs allowed; external resources must be documented; training on PhrasIS is prohibited.
- Dates: Evaluation 10-31 Jan 2027; paper in February (tentative).

## Current state
- Phase: Khởi động (C0 done)
- C0 done. A layout shortcut exists in train/dev (pairs with a reverse are never NEGATIVE_OTHER; rows without one always are): wF1 EN .78 using it. Unknown whether test keeps that layout. Swap-augmentation lowered CV. Variant budget 7/8 used.
- Numbers: tfidf_lr grouped CV (by pair_id): EN wF1 .623 / Hard .649; ES .626 / .650; EU .583 / .615; Mixed .569 / .600. Dev EN wF1 .595 Hard .603 Soft .798. Organizer pilot (DeBERTa-v3-base, EN, other data): .75 / .79 Hard / .84 Soft.

## Next step
- Decide with the user whether to ask the organizers about the test layout. C1: fine-tune XLM-R-base/mDeBERTa on EN/ES/EU, 3 seeds x 5 folds, ~2 GPU-h (needs approval and a raised variant budget logged in PROTOCOL.md).

## Open questions and unverified items
- Does the test file keep the pair/reverse layout? Submission limit (unverified).
