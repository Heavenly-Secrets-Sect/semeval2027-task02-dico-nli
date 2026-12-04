"""Prompt and label letters. Pure python (no torch): the prompt is a function of the instance's own two phrases only."""
from __future__ import annotations

from ..data import LABELS

CLASSES = sorted(LABELS)  # same order as dico_nli.c1.model.CLASSES (BACKWARD, EQUIVALENCE, FORWARD, NEGATIVE_OTHER)
LETTERS = ["A", "B", "C", "D"]  # letter k <-> CLASSES[k]
LANG = {"en": "English", "es": "Spanish", "eu": "Basque"}

SYSTEM = ("Decide the directional entailment between two short phrases. "
          "A = phrase 2 entails phrase 1 but not the reverse (BACKWARD_ENTAILMENT). "
          "B = each entails the other (EQUIVALENCE). "
          "C = phrase 1 entails phrase 2 but not the reverse (FORWARD_ENTAILMENT). "
          "D = no entailment either way (NEGATIVE_OTHER). Reply with one letter.")


def build_user(t1: str, t2: str, l1: str = "", l2: str = "", with_lang: bool = False) -> str:
    """User turn from the instance's own phrases (and, only if `with_lang`, their languages). Nothing else."""
    if with_lang:
        n1, n2 = LANG.get(l1, l1 or "unknown"), LANG.get(l2, l2 or "unknown")
        return f"Phrase 1 ({n1}): {t1}\nPhrase 2 ({n2}): {t2}"
    return f"Phrase 1: {t1}\nPhrase 2: {t2}"


def clip_phrase(tok_encode, text: str, max_tokens: int) -> str:
    """Cap one phrase at `max_tokens` tokens (never cut the answer cue). `tok_encode(str) -> list[int]`; decoding is not needed
    for short phrases, so over-long ones are cut by characters proportionally."""
    n = len(tok_encode(text))
    if n <= max_tokens:
        return text
    return text[: max(1, int(len(text) * max_tokens / n))]


PREFILL = "Answer:"  # prompted rows (C3-r2): the assistant turn is prefilled with this; the letter follows as " A".." D"


def answer_text(lab: str, prefill: str = "") -> str:
    return f"{prefill} {LETTERS[CLASSES.index(lab)]}" if prefill else LETTERS[CLASSES.index(lab)]


def chat_messages(exemplars: list[tuple[str, str, str]] = (), merge_system: bool = False, prefill: str = "") -> list[dict]:
    """System legend, then (optional) fixed few-shot exemplars as user/assistant turns, then the query turn placeholder @@PH@@.
    Exemplars come from TRAINING rows only and are the same for every evaluated instance (rule 1). With `prefill`, exemplar
    answers read "Answer: B" (the query's assistant turn is prefilled with "Answer:" by the engine)."""
    turns = []
    for t1, t2, lab in exemplars:
        turns += [{"role": "user", "content": build_user(t1, t2)}, {"role": "assistant", "content": answer_text(lab, prefill)}]
    turns.append({"role": "user", "content": "@@PH@@"})
    if merge_system:
        turns[0] = dict(turns[0], content=SYSTEM + "\n\n" + turns[0]["content"])
        return turns
    return [{"role": "system", "content": SYSTEM}] + turns


def plain_prompt(exemplars: list[tuple[str, str, str]] = ()) -> str:
    """Prompt for a base model without a chat template."""
    parts = [SYSTEM, ""]
    for t1, t2, lab in exemplars:
        parts += [build_user(t1, t2), f"Answer: {LETTERS[CLASSES.index(lab)]}", ""]
    parts += ["@@PH@@", "Answer:"]
    return "\n".join(parts)
