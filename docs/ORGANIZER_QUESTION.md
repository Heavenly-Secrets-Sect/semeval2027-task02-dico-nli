# Questions for the organizers (draft, NOT sent)

Status: draft written 2026-12-02. Do not send without the team lead's approval. No private information in this file (public repo).

## Question 1: internal reversal under rule 1

> Our model encodes each instance's two phrases in both orders internally (using only that instance's own text) and ties the predictions by an equivariant architecture, with no use of ids, row order, or other instances. Does this count as model-derived consistency under rule 1, or is internal reversal prohibited?

Context for the reply (optional to include): rule 1 says a prediction for an instance must depend on that instance alone (its two phrases and languages). The architecture computes, for the instance (a, b), g(a, b) and g(b, a) from the same two phrases with shared weights, and derives all four logits from their sum and difference, so that FORWARD and BACKWARD are exact mirrors by construction. The prediction for one instance never reads another instance, an id, the row order, or a counterpart found in the file. Training uses pair links (swap augmentation, a consistency loss between the two orders of a training pair); inference does not.

Why it matters: the answer decides whether arm A (`--arm anti`) can be a submission candidate. Until we have a written answer, arm A is a cross-validation experiment only and the default submission path is the single-pass classifier (arm B).

## Question 2: submission limit

> The Codabench submission page for the development phase shows a submission limit. Is that the limit that will apply in the final evaluation phase (10 Jan to 1 Feb 2027), i.e. how many submissions per day and in total per team, and does a failed or invalid submission count against it?

Also useful in the same message: whether "each team picks one official submission" means one ZIP covering all four tracks.
