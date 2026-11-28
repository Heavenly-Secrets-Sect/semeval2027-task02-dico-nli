# PROTOCOL: semeval2027-task02-dico-nli
Version: v1 (set at Khởi động; bump to v2 at Chốt). Frozen: 2026-11-28, commit see `git log -- PROTOCOL.md`.

## Frozen evaluation protocol (changes go in the log below, never silently)
- Primary metric and tie-break: weighted F1 (official, all 4 labels), tie-break HardCons; SoftCons reported as secondary only (gameable: constant EQUIVALENCE scores SoftCons=1.0). Per track; the task page defines no single ranking metric (three-score profile) so this choice is ours. Aggregates: mean over EN/ES/EU, and over all 4 tracks.
- Selection data and grouping (group by target / document / painting / scenario, never by row): train+dev pooled per track, 5-fold CV grouped by `pair_id` (source phrase pair: both directions, ES/EU translations and mixed variants stay in one fold), partition re-drawn per seed. Tracks selected independently. Scores computed with the organizers' `evaluation_functions` on each held-out fold.
- Dev use: repeated grouped CV on train+dev for selection; the official dev is a second check only (yes/no): yes (train -> official dev, deterministic for the TF-IDF arms; seeds 42/123/2024 for neural arms).
- Seeds: exploration 3; candidates 5 (42, 123, 2024, 7, 99). Same seeds for every compared arm.
- Selection rule: adopt a change only if the mean gain exceeds 1 SD of the reference AND the paired CI excludes 0, on grouped CV and on official dev, same direction.
- Variant budget before Chốt: 8 (count every variant tried, failures included). Used at C0: 7 (const_majority, const_equivalence, tfidf_lr, tfidf_lr_swap, tfidf_lr_swap_joint, tfidf_lr_swap_joint_struct, distilmbert x3 decode modes counted as 1) -> 1 left unless the user raises it.
- Confirmatory hypotheses (at most 3): PROPOSED, pending user approval: (H1) a fine-tuned multilingual encoder with swap augmentation + joint decode beats the best TF-IDF arm on weighted F1 and HardCons; (H2) training the mono track on the mixed-track data (other languages of the same source pairs, grouped CV) improves Basque; (H3) none yet.
- Final-submission rule (which system, chosen how, fixed before any test score is seen): PROPOSED: per track, the candidate with best mean grouped-CV weighted F1 (5 seeds; tie HardCons) that also agrees in direction on official dev; retrained on train+dev with the fixed config. Arms using the file layout (`*_struct`: linked rows never NEGATIVE_OTHER, unlinked rows always NEGATIVE_OTHER) are admissible only if the test file layout is confirmed to match train/dev (UNVERIFIED).
- Official submission limits for this task: UNVERIFIED: README says limits are configured on CodaBench and announced per phase (dev phase: codabench.org/competitions/18038). Evaluation window 2027-01-10 to 2027-01-31; paper due Feb 2027 (task page, preliminary timetable).
- Exploratory work is labelled exploratory and gets no p-values. Never use a leaderboard as a dev set.

## Change log (append only)
| Date | What changed | Why | Had results been seen? | Effect on conclusions |
|---|---|---|---|---|
| 2026-11-28 | v1 frozen at Khởi động | initial protocol | no | none |
