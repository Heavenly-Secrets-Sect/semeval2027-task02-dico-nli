# Cycles: semeval2027-task02-dico-nli
One card per cycle (one hypothesis, one release/round). Append only. The paper's ablation table is built from these.

```
## C<n> · <date> · release <tag>
H: <one sentence> | kill if: <criterion>
Run: <config diff vs C<n-1>>, seeds=<n>, GPU-h=<x> (ledger: <spent>/<envelope>)
Result: dev <metric> mean±CI vs baseline <b> and vs best-so-far <c>
Why: <1-2 lines: error slice or critic finding; write "unexplained" if so>
Decision: continue | pivot | park | promote   -> next H: <one line>
Needs user: none | <exact question>
```

## C0 · 2026-11-28 · release none (local, Mac M4 Pro, 0 GPU-h)
H: A text-only TF-IDF + LR gives a non-trivial floor; joint decode and swap augmentation help consistency | kill if: n/a (baseline)
Run: tfidf_lr / +swap / +swap+joint / +swap+joint+struct, const_majority, const_equivalence; 5-fold grouped CV (pair_id) on train+dev, seeds 42,123,2024, plus official dev; exploratory distilbert-base-multilingual-cased (dev only, 3 seeds); GPU-h=0 (ledger: 0/unset)
Result: text-only best = tfidf_lr, CV wF1/Hard/Soft: EN .623±.003/.649±.006/.825±.013, ES .626/.650/.832, EU .583/.615/.825, Mixed .569/.600/.817; official dev wF1/Hard EN .595/.603, ES .579/.614, EU .573/.607, Mixed .549/.581. Layout-aware `_struct` (UNVERIFIED on test): CV wF1 .781/.781/.747/.739, Hard .740/.742/.701/.693, dev wF1 .753/.750/.761/.715. Constant EQUIVALENCE: SoftCons 1.00 but wF1 .11. Encoder (distilmBERT, dev, 3 seeds): joint wF1 .628±.022 (EN), .617 (ES), .589 (EU); joint_struct .771/.765/.746. Pilot reference (DeBERTa-v3-base, English, different data): .75/.84/.79.
Why: swap-aug lowers CV (it only adds swapped NEGATIVE_OTHER, which then leak into reversible pairs) and joint decode with (N,N) allowed barely helps; nearly all gain comes from the layout rule (linked pair => reversible label, unlinked => NEGATIVE_OTHER). Text-only separation of NEGATIVE_OTHER is the weak point.
Decision: continue -> next H: see report (GPU cycle C1: XLM-R-base fine-tune with joint decode vs `tfidf_lr_swap_joint_struct`).
Needs user: approve C1 (hypothesis, stage, GPU-h); confirm whether layout-aware decoding is acceptable for submission and raise the variant budget if needed.
