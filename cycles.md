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

## C1 · 2026-12-02 · release c1-encoder-001 (Kaggle 2xT4, ~0.47 GPU-h per job, ~6.2 GPU-h summed over runs.csv rows)
H: A fine-tuned mDeBERTa-v3-base single-pass classifier with training-only swap augmentation and a consistency loss KL(P(f(a,b)) || permute(f(b,a))) beats the text-only floor (tfidf_lr: CV wF1/Hard EN .623/.649, ES .626/.650, EU .583/.615, Mixed .569/.600); arm A (ANTI head, internal reversal, rule-1 gray zone) adds HardCons | kill if: A's CV HardCons beats plain mDeBERTa (lambda 0) by < 0.02 (mean EN/ES/EU); drop the neural arm if it does not beat tfidf_lr by > 1 SD on wF1 and HardCons
Run: stage `c1_encoder` (code: src/dico_nli/c1, config: configs/c1_encoder_mdeberta.json); variants plain (lambda 0, 0.1, 0.5, 1 on EN; lambda 0 on ES/EU/Mixed) and anti (all four tracks); 5-fold grouped CV (pair_id) on train+dev x seeds 42/123/2024 (Mixed: seed 42 only) plus train -> official dev fit; lr 2e-5, 4 epochs, fp16, max_len 64. Variants used: +5 (12/14).
Result (grouped CV mean±SD | official dev; wF1 / HardCons / SoftCons; source: summary.json of the release):
- plain lambda=0: EN .774±.009 / .749±.014 / .816±.010 | .778 / .747 / .805; ES .750 / .712 / .793 | .738 / .699 / .780; EU .707 / .663 / .767 | .738 / .690 / .752; Mixed .759 / .772 / .862 | .744 / .743 / .830.
- plain lambda sweep on EN (CV): lambda 0.1 / 0.5 / 1 -> wF1 .774 / .767 / .761, HardCons .748 / .745 / .740. The training-only consistency loss gave no gain (slightly worse); lambda* = 0 by the selection rule.
- ANTI arm (A): EN .805±.002 / .824±.004 / .898±.004 | .821 / .838 / .901; ES .778 / .796 / .895 | .776 / .803 / .893; EU .727 / .739 / .866 | .748 / .767 / .872; Mixed .759 / .791 / .901 | .750 / .785 / .889.
- Kill rule A NOT triggered: CV HardCons gain of ANTI over plain lambda 0: EN +.075, ES +.085, EU +.076, Mixed +.019; mean EN/ES/EU +.0785 vs margin .02.
- vs C0 tfidf_lr (EN CV wF1 .623 / Hard .649): plain lambda 0 EN is .774 / .749. Organizers' pilot (DeBERTa-v3-base, EN, different data): wF1 .75 / Hard .79 / Soft .84, not directly comparable.
Caveats: (1) the ANTI arm reverses each instance internally at inference using only that instance's own text; this is a rule-1 GRAY ZONE pending an organizer ruling, so the plain arm is the rule-1-safe submission candidate. (2) The seeds only change fold assignment and initialisation, so the SDs understate uncertainty. (3) No paired test has been run yet; the selection rule's paired-CI condition is not yet checked. (4) Mixed is a single seed, so its SD is 0 by construction.
Why: the gain of ANTI is concentrated in HardCons and SoftCons (consistency between a pair and its reverse), as expected from an architecture that enforces it; plain wF1 is already well above tf-idf. Detailed error slice: unexplained.
Decision: continue -> next H (C1b): plain arm with a larger or Basque-capable encoder, 5 seeds; paired test anti vs plain; keep LLM LoRA (c2_llm_lora) as a comparison only.
Needs user: send docs/ORGANIZER_QUESTION.md (internal reversal under rule 1; submission limit); approve C1b.

## C1b · 2026-12-03 · release c1b-night-001 (not yet released; Kaggle 3 sessions x 2xT4)
H: With the rule-1-safe plain head, a larger or differently pre-trained encoder (xlm-roberta-large, multilingual-e5-large, LaBSE, BERTeus on Basque only) beats mDeBERTa-v3-base on grouped-CV weighted F1 and HardCons | kill if: no encoder beats mDeBERTa by more than 1 reference seed SD on BOTH CV wF1 and HardCons (mean EN/ES/EU, per-seed means, 5 seeds) -> park encoder swapping, next hypothesis C2 LoRA LLM (c2_llm_lora)
Run: stage `c1b_night` (code src/dico_nli/c1b, config configs/c1b_encoders.json, reuses c1.run); plain head, lambda 0 (C1 lambda*), `anti` head NOT run (gray zone); 5-fold grouped CV by pair_id (an instance and its reverse always in one fold, asserted at runtime) on train+dev x seeds 42/123/2024/7/99 + train -> official dev, same folds for all encoders; Mixed track seed 42 only, session 3 only; fp16, max_len 64, 4 epochs. Session 1: xlmr_large (lr 1e-5). Session 2: e5_large (lr 1e-5, mean pooling). Session 3: mdeberta 5-seed reference (C1 settings), labse (BERT-base, 109 languages incl. Basque), berteus_eu (ixa-ehu/berteus-base-cased, Basque-only, track 3 only; if unavailable fallback is mDeBERTa = reference, so skipped and logged), Mixed. Basque choice: LaBSE for all tracks (cross-lingual alignment, ungated, verified on the Hub 2026-12-03) plus BERTeus for EU only. Planned GPU-h (extrapolated, UNVERIFIED: C1 plain mDeBERTa ~1 min per job on one T4; large ~5x): s1 ~11 GPU-h (~5.5 h wall on 2 GPUs), s2 ~11, s3 ~6 (~3 h wall); total ~28 GPU-h. Variants +4 (16/14, needs approval, see PROTOCOL change log).
Analysis: per session `paired_session<k>.json` (session 3 only has mdeberta, so cross-session comparisons are made offline: `python -m dico_nli.analysis.paired_dev --runs mdeberta=... xlmr_large=... e5_large=... labse=... --reference mdeberta --root data/task-repo`). Decision lists `promote_candidates` and `park_encoder_swapping_go_c2_llm_lora`.
Result: pending
Why: pending
Decision: pending
Needs user: approve variant budget 14 -> 16; confirm release (3 sessions, ~28 GPU-h vs the ~30 GPU-h weekly account quota).
