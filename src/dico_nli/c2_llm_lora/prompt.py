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
