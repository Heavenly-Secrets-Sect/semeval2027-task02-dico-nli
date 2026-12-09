# PAPER_PLAN: semeval2027-task02-dico-nli
Written 2026-12-03, before the C2 (LoRA LLM) results and before any test data. This is the pre-registered framing of the system paper: research questions, tables, and the experiments still to run. Numbers marked DONE come from `runs.csv` / `cycles.md`; nothing here changes the frozen `PROTOCOL.md` (proposals for its change log are listed in section 9).

## 1. Task
SemEval-2027 Task 2 DiCo-NLI (https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/). Input: one ordered phrase pair (a, b) with its languages. Output: one of EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER. The data contains each reversible pair in both orders, so a consistent system must mirror FORWARD/BACKWARD and keep EQUIVALENCE when the order is swapped. Metrics per track (official `evaluation_functions`): weighted F1, SoftCons, HardCons. There is no single ranking metric; we select on wF1 then HardCons and report SoftCons as secondary because a constant EQUIVALENCE prediction scores SoftCons 1.0. Tracks: EN, ES, EU (Basque), Mixed (cross-lingual pairs); train 3,042 per monolingual track (Mixed 18,252), dev 660 (Mixed 3,960). We enter all four tracks. The paper analyses EN/ES/EU fully and Mixed with fewer seeds. Codabench rule 1: each prediction may depend only on that instance's two phrases and languages. Ids, row order, file properties, the link to the reversed counterpart, and cross-track predictions are all forbidden. Pair links may be used in training.

## 2. Paper type and title
- **Primary: PARADIGM COMPARISON under rule 1.** We compare classical TF-IDF+LR, fine-tuned multilingual encoders (5 models) and a QLoRA-tuned 7B LLM classifier on the same grouped-CV protocol, and add an analysis of where directional inconsistency comes from. Optional: a zero-shot LLM row (dev only).
- **Why not PROPOSE:** we hoped the training-time consistency loss would be the contribution, but it failed: λ ∈ {0.1, 0.5, 1} was no better than λ=0 on EN CV (C1). The only method with a real gain is the antisymmetric `anti` head (+.078 HardCons), and it reverses each instance internally at inference, which is a rule-1 gray zone with no organizer answer yet. Most of the comparison is already DONE, so this paper type works whether the LLM wins or loses.
- **Upgrade (hybrid):** if the organizers allow internal reversal in writing, `anti` becomes the submitted system and the paper's second contribution, "consistency by construction beats consistency by regularisation".
- **Fallback:** if the organizers forbid `anti` or never answer, it stays in the paper as a clearly labelled *unsubmitted* analysis row. If the LLM run fails technically, we report it as a negative cost/benefit result. The paper then rests on the mDeBERTa system plus the consistency analysis, which turns it into a REUSE-type paper with the same tables.
- **Working title:** "<Team> at SemEval-2027 Task 2: Encoders vs. QLoRA-Tuned LLMs for Direction-Consistent NLI in English, Spanish and Basque". Upgrade variant: "...: Consistency by Construction, Not by Regularisation".

## 3. Research questions, hypotheses, contributions
- **RQ1 (paradigm).** Which paradigm gives the best wF1 and HardCons per GPU-hour when every prediction must depend on the instance alone? Paradigms: classical, fine-tuned encoder, QLoRA LLM (and optionally zero-shot LLM). Answered by Table 1 plus the cost columns of Table 2.
  - H1a: mDeBERTa-v3-base ≫ TF-IDF+LR. Already supported: CV mean wF1/Hard .744/.709 vs .611/.638.
  - H1b: the QLoRA Qwen2.5-7B classifier does not beat mDeBERTa by more than 1 seed SD on both wF1 and HardCons. This is our prior from the pilot paper (its decoder family was weakest), written down before C2 results. The C2 gate decides it.
- **RQ2 (consistency).** Does directional consistency come from training signals (swap augmentation, KL consistency loss) or from architecture (weight-tied antisymmetric head)? How much would forbidden test-time pair access add on top? Answered by Table 3 and Table 4.
  - H2a: training-time signals do not raise HardCons. Partly DONE for the KL term (λ sweep).
  - H2b: `anti` raises HardCons by ≥ .02 (CV mean EN/ES/EU). Observed +.078 on 3 seeds; needs the 5-seed paired test.
- **RQ3 (language).** How large is the EN → ES → EU drop, and does Basque-specific pretraining (BERTeus), cross-lingual alignment (LaBSE) or LLM scale close it? Answered by Table 2 and Figure 1.
  - H3: no alternative closes the Basque gap. Already supported for the encoders: BERTeus and LaBSE are below mDeBERTa on EU. LLM still open.
- **Contributions:**
  - A rule-1-compliant, seed-controlled comparison of 3 to 4 paradigms and 5 encoders over EN/ES/EU. It uses grouped CV by `pair_id` and paired tests, and reports cost.
  - A negative result: training-only consistency regularisation does not improve HardCons.
  - A positive or analysis result: a weight-tied antisymmetric head improves HardCons by about .08 using only the instance's own text.
  - A dataset-hygiene finding: a file-layout shortcut (linked rows are never NEGATIVE_OTHER) lets TF-IDF reach mDeBERTa-level wF1 on dev. This is reported as forbidden analysis and as a note for the organizers and future users.
  - A Basque finding: language-specific encoders do not help.

## 4. Related work positioning (URLs marked [U] are cited from memory and were not opened)
- Task and pilot: the DiCo-NLI task page and the LREC 2026 pilot paper (https://lrec.elra.info/lrec2026-main-423, link taken from the task README). Reused: the pilot's family comparison (encoder > enc-dec > decoder on EN). New: multilingual tracks, Basque, LoRA-scale LLM instead of OPT-125M, and the rule-1 setting.
- Reversal as a stress test: Berglund et al., Reversal Curse, ICLR 2024 (URL in the task README). Our work is only motivated by it; we do not test parametric reversal.
- Symmetry and consistency in NLI: Wang et al. 2019 swap test (AAAI; arXiv 1809.02719 [U]); Minervini & Riedel 2018 adversarial logical regularisation (https://aclanthology.org/K18-1007/ [U]); Li, Gupta & Srikumar 2019 logic-driven consistency losses (https://aclanthology.org/D19-1405/ [U]). Reused: the loss idea (our KL term). New: we show it does not help here and contrast it with a by-construction head that ties the two directions like pairwise-ranking scorers do (RankNet-style antisymmetry, Burges et al. 2005 [U]).
- Encoders: mDeBERTa-v3 (He et al. 2023, arXiv 2111.09543 [U]), XLM-R, multilingual-E5, LaBSE, BERTeus. These are reused off the shelf.
- LLM fine-tuning: QLoRA (Dettmers et al. 2023, arXiv 2305.14314 [U]) and Qwen2.5. Reused. New: a classification head over 4 answer-letter logits on fp16-only T4 GPUs.
- Basque NLI: XNLIeu (Heredia et al. 2024, https://aclanthology.org/2024.naacl-long.234/ [U]) for context on the Basque gap. Latxa (Basque LLM) is mentioned as untested.

## 5. MAIN RESULTS TABLE (Table 1)
**Columns:**
- wF1 and HardCons for EN, ES, EU, Mixed, plus Avg(EN/ES/EU), which gives 10 numeric columns.
- SoftCons goes to an appendix table.
- Body = grouped 5-fold CV (by `pair_id`, train+dev pooled, partition re-drawn per seed) mean ± seed SD.
- A second block gives official-dev scores (train → dev, mean over seeds).
- Final row = official test (filled after the evaluation phase).

**Protocol:**
- Seeds 42/123/2024/7/99 (5) for candidates and 3 for screening; the same folds for every arm. Folds are a deterministic function of the seed (`evalutil.grouped_folds`), so C1, C1b and C2 share folds per seed.
- Significance: (i) exact paired sign-flip over seeds on CV (minimum p .0625 with 5 seeds, so it is reported as consistency of sign); (ii) a pair_id-cluster bootstrap (2000 resamples) of the paired difference on official dev (`analysis.paired_dev`, exists); (iii) NEW, 0 GPU-h, for more power: the same cluster bootstrap on the pooled OOF predictions (every train+dev row has one OOF prediction per seed).
- Noise: the C1b mDeBERTa re-run on another Kaggle account reproduced C1 **bit for bit** (OOF file `track1/s42_f0.csv` identical; all 10 shared per-seed scores equal to 4 decimals; checked 2026-12-03). For the encoders, run-to-run noise is therefore 0 and the seed SD is the noise term. The LLM (QLoRA, bitsandbytes) has not been checked for determinism; see c2-r2.

| # | System (paradigm) | Status | Source / numbers (CV mean EN/ES/EU wF1 / Hard) |
|---|---|---|---|
| 1 | Constant majority / constant EQUIVALENCE (trivial) | DONE | C0 (EN wF1 .110; Soft 1.0 for EQUIVALENCE) |
| 2 | TF-IDF + LR, text only (classical floor) | DONE | C0, 3 seeds: .611 / .638 (EN .623/.649) |
| 3 | Qwen2.5-7B zero-shot prompt (LLM, no training), grouped CV + official dev, all tracks | DONE c3-r3 s13 `qwen7b_zs_pf` (prefill, answer mass >= .958 on every chunk; replaces the suspect c3-r1 `qwen7b_zs` .291/.149) | CV .272 / .017 (EN .284/.021, ES .297/.022, EU .236/.007; Mixed .177/.015); dev EN .294/.036, ES .306/.018, EU .227/.007; almost never predicts BACKWARD; 1.13 GPU-h |
| 3b | Qwen2.5-7B 4-shot prompt (fixed exemplars from the training part), CV + dev, EN/ES/EU 3 seeds, Mixed seed 42 | DONE c3-r3 s13 `qwen7b_fs4_pf` (mass >= .999 every job) | CV .283±.017 / .152 (EN .318/.167, ES .302/.177, EU .230/.112; Mixed .228/.150); dev EN .327/.178, ES .323/.173, EU .248/.087; all dev CIs vs mDeBERTa exclude 0; 3.67 GPU-h |
| 4 | mDeBERTa-v3-base, plain head, swap aug (encoder) | DONE | C1b, 5 seeds: .744 / .709; dev EN .782/.754, ES .739/.702, EU .729/.684; Mixed 1 seed .759/.772 |
| 5 | Best other encoder, multilingual-e5-large (encoder) | DONE | C1b, 5 seeds: .717 / .668 (the full list goes to Table 2) |
| 6 | Qwen2.5-7B QLoRA classifier (LoRA-LLM), EN/ES/EU | DONE 5 seeds (C2 42/123/2024 + c3-r3 s2-s4 7/99) | .761±.004 / .696±.011 (EN .821/.768, ES .806/.748, EU .655/.571); dev EN .827/.773, ES .802/.737, EU .631/.551; dev Δ vs mDeBERTa wF1 EN +.045, ES +.063 (CIs exclude 0), EU -.098; 22.6 + 14.0 GPU-h |
| 6b | Basque-capable LLMs QLoRA, EU, 3 seeds: Latxa-Llama-3.1-8B-Instruct; Aya-Expanse-8B; Llama-3.1-8B (Latxa's base) | DONE c3-r3 s5/s6/s11 (no fallback) | Latxa .794±.001/.742±.004, dev .790/.728 (Δ vs mDeBERTa CV +.088/+.079, dev +.053 [.020,.084] / +.039 [-.004,.082]; vs Qwen-7B +.144/+.180) = best EU system; Aya .653/.580 (dev .647/.573); Llama-3.1-8B .691±.029/.620 (dev .616/.521). 9.9/7.0/9.1 GPU-h. Exploratory; EU submission needs P3. **P3 DONE c3-r4 s1 (seeds 7/99, 6.7 GPU-h): PASSED. Latxa 5 seeds CV .790±.007/.737±.008 (Δ vs mDeBERTa +.081/+.072, 5/5 seeds, dev .787/.725, Δ +.059 [.028,.088] / +.041 [.000,.082]); `ens_latxa8b_mdeberta_avg5` .783±.007/.752±.007 (Δ +.075/+.087, 5/5, dev .791/.750, Δ +.063 [.042,.083] / +.066 [.036,.094]); both pass, tie-break on CV wF1 -> EU submission = Latxa alone. Seeds 7/99 alone: Latxa .783/.728** |
| 6c | Second/third LLM family QLoRA, EN + ES, 3 seeds: Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct | DONE c3-r3 s7-s10 | Mistral EN .816/.765, ES .721±.068/.646 (4/15 folds under-trained, guard floor too lax; dev ES .770/.691; **DONE c3-r4 s3 (exploratory, floor .60): 4/4 reruns trained (1 half-lr retry, 0 FAILED_TRAINING); 11 + 4 folds ES CV .783±.014/.713±.027 (Δ vs mDeBERTa +.033/+.001); the c3-r3 row stays as reported**); Llama EN .810/.749, ES .796/.743 (dev .815/.755, .782/.722). Both gain ~+.04 wF1 over mDeBERTa on EN/ES (dev CIs exclude 0), HardCons gain n.s.; Qwen-7B stays best on EN/ES |
| 6d | Qwen2.5-14B QLoRA, EN, 1 seed (scale/feasibility); 3 seeds after c3-r4 | DONE c3-r3 s12 (s42, 5.4 GPU-h, micro-batch 4, slim head); **DONE c3-r4 s2: seeds 123/2024 (9.6 GPU-h) -> 3 seeds CV .831±.002/.788±.002, dev .836/.795; vs Qwen-7B same seeds CV +.010/+.025 (3/3 seeds), dev +.004 / +.014 n.s.; vs mDeBERTa dev +.058 [.029,.088] / +.048 [.010,.090]** | CV .829/.786, dev .844/.816 (vs Qwen-7B s42 +.005/+.018 n.s.; vs mDeBERTa dev +.057/+.069, CIs exclude 0) |
| 7 | mDeBERTa + Qwen-7B probability average (cross-paradigm ensemble); 5-seed version PRE-REGISTERED as P2 (PROTOCOL 2026-12-04) | DONE 5 seeds (c3-r3 + `analysis.c3_offline --seeds 42 123 2024 7 99`), P2 ADOPTED (Δ +.039/+.042 > 1 SD, 5/5 seeds); dev agrees EN/ES, not EU | CV .783±.004 / .750±.008 (EN .826/.802, ES .802/.772, EU .721/.677); dev .785/.749 (EN .836/.807, ES .798/.766, EU .722/.672) |
| 7b | Per-language hybrid (LLM for EN/ES, mDeBERTa for EU; rule fixed on CV OOF before dev), EXPLORATORY / POST-HOC | DONE offline 2026-12-03 (`hybrid_lang_cv`) | CV .777 / .722; dev .792 / .737 |
| 8 | mDeBERTa `anti` head (rule-1 GRAY ZONE; "not submitted" unless allowed) | DONE 5 seeds (C1 + c3-r1 s1 seeds 7/99) | .767±.008 / .781±.012 (EN .802/.820, ES .776/.790, EU .724/.734); Δ vs mDeBERTa +.023 / +.073 (sign-flip p .062, 5/5 seeds); dev Δ Hard +.082/+.103/+.084, CIs exclude 0; kill rule not triggered |
| 9 | Submitted system: 5-seed probability average of the best admissible arm, refit on train+dev, official test | TODO c4-r1 (after 10 Jan); systems fixed 2026-12-09: EN/ES P2 ensemble, EU Latxa-8B (P3), Mixed mDeBERTa | — |
| ref | Organizer pilot DeBERTa-v3-base (EN, different data) | cited | .75 wF1 / .79 Hard, not comparable |

**Counts:** DONE 5 (rows 1, 2, 4, 5, 6) + 2 offline exploratory (7, 7b), DONE-partial 1 (row 8), BUILT for c3-r1 6 (3, 3b, 6b, 6c, 6d, 8 seeds 7/99), TODO 1 (row 9). Row 6 result (2026-12-03): the C2 gate failed (wF1 +.014 > 1 SD, HardCons -.020), so H1b holds on the pre-registered mean; per track the LLM wins EN/ES and loses EU by a wide margin (RQ3). c2-r2 is skipped. Mixed is filled by mDeBERTa (and `anti`) only; the LLM is "—" for Mixed (cost), with a footnote.

## 6. Ablation / analysis tables and figures
| ID | Content | RQ | Status |
|---|---|---|---|
| T2 Encoder and cost table | mDeBERTa, e5-large, LaBSE, XLM-R-large, BERTeus (EU) and Qwen-LoRA. Columns: EN/ES/EU wF1/Hard, paired dev Δ vs mDeBERTa with 95% CI, params (total/trainable), GPU-h per fold job. XLM-R-large footnote: "fp16 optimisation failure (39/90 jobs wF1 < .5), not a capacity result" | RQ1, RQ3 | DONE C1b (dev CIs in cycles.md); LLM row DONE C2; xlm-r-large retune DONE c3-r1 s2: still collapses (49/54 mono jobs wF1 < .5 despite 51 fp32 retries; CV .386/.268; Mixed .676/.671) -> footnote "optimisation failure on small data, not fp16"; Latxa / Aya / Llama-3.1 / Mistral / Qwen-14B DONE c3-r3 (see rows 6b-6d) |
| T3 Consistency ladder | (a) plain without swap aug; (b) + swap aug (= row 4); (c) + KL λ 0.1/0.5/1 (EN); (d) `anti` (architecture); (e) forbidden reference: test-time joint decode over the pair using OOF probabilities (analysis only, labelled as violating rule 1) | RQ2 | (b), (c) DONE C1; (d) DONE 5 seeds (Hard +.073 vs (b)); (a) `plain_noswap` DONE 5 seeds (c3-r1 + c3-r3 s1; P1 NOT ADOPTED: wF1 -.0070 < -1 SD .0063): .737±.004/.742, Hard +.033 over swap aug (5/5 seeds; dev mean +.033 [.022,.045]), wF1 -.007 -> swap augmentation lowers consistency; (e) TODO offline 0 GPU-h (`analysis.decode` on mDeBERTa OOF) |
| T4 Error decomposition | For plain, `anti` and LLM: HardCons failures split into both-wrong / direction not mirrored / EQUIVALENCE↔entailment / reversible↔NEGATIVE_OTHER, plus per-label F1 and a confusion matrix (appendix) | RQ2 | TODO offline 0 GPU-h from OOF (needs the C2 OOF for the LLM column) |
| T5 Layout shortcut (half table or a paragraph) | TF-IDF text-only vs + layout rule: CV wF1 .623 → .781 (EN). Shows that file structure, not text, carries most of the NEGATIVE_OTHER signal; this is why rule 1 matters | RQ2 context | DONE C0 |
| F1 Per-language bars | wF1 and HardCons per track per paradigm (rows 2, 4, 6, 8) | RQ3 | DONE except LLM (RUNNING) |
| F2 Architecture sketch | plain head vs `anti` head (s = g(a,b)+g(b,a), d = g(a,b)−g(b,a), tied FWD/BWD) | RQ2 | TODO (drawing only) |
| A1 Appendix | SoftCons for all rows; hyper-parameters; seed-level scores; determinism check | — | mostly DONE |

Dropped as nice-to-have:
- PROTOCOL H2 (train the mono track on Mixed-track data to help Basque): 3 to 6 GPU-h for one extra row. Dropped unless a spare session appears; it goes to Limitations.
- Re-tuning XLM-R-large: not needed for any RQ; a footnote suffices.
- Mixed-track LLM: dropped for cost.
- Multi-seed Mixed for the encoders: kept at 1 seed CV, with 5 seeds in the final fit.

## 7. Trial / dev-phase submission
- **System:** mDeBERTa plain, a 5-seed probability average of the existing official-dev predictions (`c1b/mdeberta/oof/plain_l0/track{1,2,3}/s*_fdev.csv`; Mixed seed 42 from session 3). It is built offline on the Mac (CSV averaging, no model inference), so it costs 0 GPU-h. A seed average is per instance and therefore rule-1-safe.
- **Purpose:** a format and pipeline check only. The local scorer and Codabench must agree to 4 decimals. The leaderboard is never used for selection.
- **When:** this week (by 2026-12-07), after reading the limits on the submission page of Codabench 18038. Use one submission. The ZIP should include a draft `description.txt` (system type, models, data = final_data train/dev only, no PhrasIS, a statement that each instance is predicted independently).
- **Needs the owner's OK** (CLAUDE.md: never submit without asking) and a team registration.
- **Real evaluation:** test data opens 10 Jan 2027 07:00 GMT+7 and the window closes 1 Feb 06:59 GMT+7. Target the official submission by about 20 Jan to keep slack. The submitted system is fixed by the rule in section 8 before any test score is seen.

## 8. Remaining experiment plan
Tags follow the hub convention `c<n>-r<N>`; `c2-lora-001` is mapped to c2-r1.

1. **c2-r1 (RUNNING, c2-lora-001, 3 sessions EN/ES/EU, about 13 GPU-h typical, 26 pessimistic).**
   - Fills: row 6, the T2 LLM row, the LLM column of T4, and F1.
   - Decision (pre-declared in PROTOCOL): `analysis.c2_decide`. The LLM continues only if it beats mDeBERTa by more than 1 seed SD on BOTH CV wF1 and HardCons (≥ about .750 / .720). Otherwise the LLM line is parked and row 6 stays in the paper as a negative paradigm result with its cost.
   - Also report sessions that fell back to Qwen2.5-3B, and do not average across model sizes.
2. **Offline, 0 GPU-h, on the Mac, after c2-r1 (reading CSVs and scoring only, no training or inference):**
   - pooled-OOF cluster bootstrap for all pairs in Tables 1 and 2;
   - T3(e) joint-decode reference on the mDeBERTa OOF;
   - the T4 decomposition;
   - row 7 ensemble, only if row 6 passes or is within 1 SD;
   - the dev-phase submission ZIP (section 7).
3. **c3-r0 smoke + c3-r1 — SUPERSEDED (2026-12-03) by the big C3 round: 7 sessions, about 47 GPU-h central (cycles.md C3, configs/c3_round.json). The plan below is kept for the record; `qwen_zeroshot` became `qwen7b_zs` + `qwen7b_fs4` on CV and dev, and the dry run is `final_dry`.**
   - Preconditions: owner approves the budget; the arms use existing code plus a `c3_final` stage.
   - s1 arm `anti`:
     - adds seeds 7/99 for EN/ES/EU (2 seeds × 3 tracks × 6 jobs = 36 jobs at about 4 min ≈ 2.4 GPU-h);
     - seeds 42/123/2024 are reused from C1 because the folds are identical;
     - fills row 8 and T3(d) with 5 seeds.
     - Kill: keep the protocol rule (drop `anti` if the CV HardCons gain < .02).
   - s2 arm `plain_noswap`:
     - EN/ES/EU, 3 seeds × 6 jobs = 54 jobs, about 1.1 GPU-h;
     - fills T3(a);
     - no decision depends on it, so it is reported whichever way it goes.
   - s2 arm `qwen_zeroshot`:
     - official dev EN/ES/EU, inference only, about 0.5 GPU-h including the model load;
     - fills row 3; optional.
   - s2 `c3_final` dry run:
     - train → dev, treating dev as unlabeled test: ids shuffled, `pair_id` column dropped, predicted one instance at a time with `eval_batch` 1;
     - 4 tracks × 1 seed, about 0.4 GPU-h;
     - its output must match the row-4 dev predictions of seed 42 within padding numerics;
     - this proves the test pipeline before 10 Jan.
4. **c2-r2 (CONDITIONAL: only if the c2-r1 gate passes; 3 sessions, about 9 GPU-h).**
   - LLM seeds 7/99 for the 5-seed paired test.
   - Plus one repeated job (seed 42, fold 0, EN) to measure the LLM's run-to-run noise. If that noise exceeds the seed SD, the claim must use the pooled SD.
   - If the gate fails, skip this round entirely.
4b. **c3-r4 (DONE, ingested 2026-12-09: P3 PASSED, EU = Latxa alone; see rows 6b-6d; BUILT 2026-12-05, configs/c3r4_round.json, 3 sessions, ~21.3 GPU-h central): s1 Latxa EU seeds 7/99 (PRE-REG P3, 6.6 GPU-h); s2 Qwen-14B EN seeds 123/2024 (10.8); s3 Mistral ES 4-fold rerun under the amended held-out floor .60 (exploratory, 3.9).** Fills rows 6b (P3), 6c (Mistral ES caveat) and 6d (3 seeds). After ingest: `analysis.c3_offline --llm-arm latxa8b_lora --tracks 3 --seeds 42 123 2024 7 99` for P3 arm b; P3 arm a from the job jsons + `analysis.paired_dev`.
5. **c4-r1 (after 10 Jan 2027, about 2 GPU-h plain; +2 if `anti` is allowed; +3 if the LLM is promoted).**
   - Final fit on train+dev with 5 seeds per track, predict the test files, average the probabilities, then build the ZIP and `description.txt`.
   - **Final-system rule, fixed now:** `anti` if a written organizer permission exists by 9 Jan; else the best rule-1-safe candidate by the PROTOCOL final-submission rule (mDeBERTa plain, or the row-7 ensemble or LLM only if they passed the gate). As of 2026-12-09: EN/ES = P2 Qwen-7B + mDeBERTa average, EU = Latxa-8B QLoRA alone (P3), Mixed = mDeBERTa plain; c4-r1 adds Latxa EU 5-seed train+dev fits (~3 GPU-h) and the P2 Qwen-7B EN/ES fits.

**GPU accounting:** spent so far 6.2 (C1) + 15.5 (C1b) + c2-r1 (13 to 26). Mandatory remaining is about 6.5 GPU-h (c3-r1 + c4-r1 plain); the conditional extras total about 14. The ledger's first estimate for this task was 15 GPU-h, and it is already exceeded. The ledger needs a re-base (section 9).

## 9. Risks, fallback, owner decisions
**Risks:**
1. The organizers forbid internal reversal or never answer. `anti` then becomes an unsubmitted analysis row and the headline is the paradigm comparison. This is still a full paper.
2. The LLM fails (fp16 NaN on Qwen2.5 trained in bf16, a 3B fallback, or a timeout). It is then reported as a negative result with cost; Table 1 keeps a row with "3B fallback" marked.
3. The test-file format differs: unscored instances, no `pair_id`, NEGATIVE_OTHER rows without reverses. Covered by the c3 dry run on stripped dev.
4. Weak statistical power: 5 seeds give a minimum sign-flip p of .0625. Mitigated by the pooled-OOF cluster bootstrap and dev bootstrap, with effects reported as Δ ± CI rather than p-values.
5. Variant-budget hygiene: C1b and C2 ran before the budget was raised, so they are exploratory until it is approved. A reviewer will not see this, but the protocol log must be honest.
6. Ranking: a single-instance mDeBERTa at about .74 wF1 is likely mid-table. A SemEval system paper is accepted on clarity and analysis, not rank.

**Fallback story** (if both `anti` and the LLM fail): "Under strict per-instance prediction, a well-tuned base-size multilingual encoder is the best and cheapest choice. Neither larger or language-specific encoders nor a 7B QLoRA model beat it. Consistency losses do not buy consistency, and most of the apparent consistency signal in the data comes from file layout." This is still a full paper.

**Three decisions for the owner:**
1. **Send `docs/ORGANIZER_QUESTION.md` now.** The answer decides `anti`'s role, and organizers may take weeks; the dev phase ends 10 Jan.
2. **Approve the variant budget 14 → 21, declared before the C2 results are read:**
   - C1b +4 and C2 +1 (the pending 17);
   - `qwen_zeroshot` +1, `plain_noswap` +1, the seed ensemble +1, the cross-paradigm ensemble +1.
   - Also confirm dropping PROTOCOL H2 (mixed-data training for Basque), and re-base the GPU ledger for this task to about 45 GPU-h.
3. **Approve c3-r1 (about 4.5 GPU-h)** and the single dev-phase format submission. Also say whether c2-r2 (+9 GPU-h) should run automatically if the C2 gate passes.

## 10. Paper skeleton (SemEval system paper: 5 pages + references; Limitations does not count toward the limit)
- **Introduction (0.5 p):** the reversal-consistency NLI task, rule 1 (per-instance prediction), our three RQs and findings in one paragraph.
- **Background (0.5 p):** the task, data, tracks, and the three metrics, including why SoftCons is gameable. Pilot results. Related work in one compact paragraph.
- **System overview (1.0 p):** the shared single-pass input format, swap augmentation, the KL consistency loss, the `anti` head (F2) and its rule-1 status, the QLoRA classifier (answer-letter logits, held-out sanity guard), and the zero-shot prompt.
- **Experimental setup (0.5 p):** grouped CV by `pair_id`, seeds, official dev, hyper-parameters, hardware (2×T4, fp16), determinism check, tests, and the final-fit procedure.
- **Results (1.0 p):** Table 1 (paradigms) and Table 2 (encoders + cost); official test rank.
- **Analysis (1.25 p):** Table 3 (consistency ladder), Table 4 (error decomposition), Figure 1 (languages, Basque), and the layout-shortcut finding.
- **Conclusion (0.25 p):** which paradigm, why, at what cost; consistency by construction vs by regularisation.
- **Limitations (unnumbered):** 5 seeds; one lr per encoder; XLM-R-large instability; no Mixed LLM; untested Basque LLM (Latxa); gray-zone status of `anti`.
