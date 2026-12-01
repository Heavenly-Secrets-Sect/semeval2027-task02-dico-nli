# RESEARCH: semeval2027-task02-dico-nli
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## IMPORTANT: rule 1 forbids the layout shortcut (Codabench 18038 Terms, read 2026-12-02)
"A prediction for an instance must depend on that instance alone: its two phrases and their languages." Systems must NOT use instance or pair identifiers, row order, any property of the files, the link between an instance and its reversed counterpart (from the files OR recovered by matching texts), or predictions/texts from one track to label another. Consistency must come from the model, not from a step that copies or mirrors one prediction onto another. Test files have opaque ids, NO pair_id, and some unscored instances; predict every instance. So: do NOT submit the `link_reverses`, joint-decode or layout-rule variants of C0 (they are fine only as a documented analysis of the dev data). Pair links in TRAINING (e.g. swap augmentation) do not look prohibited, but a symmetric architecture that reverses an instance internally needs an organizer ruling.
## Other verified facts
- No approval. Development until 10 Jan 06:59 GMT+7; final evaluation 10 Jan 07:00 to 1 Feb 06:59 GMT+7. The final ZIP must include description.txt (system type, models/resources, whether each instance is predicted independently); the organizers may ask top teams for code and models. Each team picks one official Codabench submission. System paper required to appear in the official results. Scores: Weighted F1, SoftCons and HardCons per track (no single ranking metric). PhrasIS and copies of the source data are forbidden; LLMs and external resources are allowed if documented.
- C0 numbers (grouped CV by pair_id): tfidf_lr EN wF1 .623 / Hard .649, ES .626/.650, EU .583/.615, Mixed .569/.600.
## Candidate methods
1. Fine-tune XLM-R-base or mDeBERTa on single instances (no pair link at inference), 3 seeds x 5 folds, ~2 GPU-h. Backup: tfidf_lr.
2. LLM QLoRA (Qwen/Llama 7-8B) per instance, 10-20 GPU-h; Basque is weak.
3. Symmetry from the model: train with reversed-pair augmentation and a consistency loss between f(a,b) and f(b,a) computed inside one forward pass from the instance text alone (ask the organizers first).
4. Cross-lingual transfer with the Mixed track (18k) and ensemble.
## First cycle and kill criterion
C1 = method 1 on EN/ES/EU. Select on wF1 and HardCons; report SoftCons as secondary (constant EQUIVALENCE gets SoftCons 1.0). Kill if gain over tfidf_lr is below 1 SD. Variant budget used: 7/8 (raise it in PROTOCOL.md first).
## Risks
Crowded task; Basque low-resource; rule 1 ambiguity for symmetric designs.
