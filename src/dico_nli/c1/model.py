"""Models and losses for C1.

Rule 1 (Codabench 18038): a prediction depends on the instance alone. Both arms predict from the
instance's own two phrases. Pair links are used only to build TRAINING batches / losses.

- PlainClassifier (arm B): single pass g(a,b) -> 4 logits. Training-only: swap augmentation and
  KL(P(f(a,b)) || permute(P(f(b,a)))) between the two orders of a training pair.
- AntiClassifier (arm A, `--arm anti`): RULE-1 GRAY ZONE, pending organizer ruling (docs/ORGANIZER_QUESTION.md).
  Encodes the instance's own phrases in both orders with shared weights; s = g(a,b)+g(b,a), d = g(a,b)-g(b,a);
  EQUIVALENCE/NEGATIVE_OTHER from an MLP on s, FORWARD = w.d, BACKWARD = -w.d (tied), so
  logits(b,a) == permute(logits(a,b)) by construction.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..data import LABELS, REVERSE

CLASSES = sorted(LABELS)  # BACKWARD_ENTAILMENT, EQUIVALENCE, FORWARD_ENTAILMENT, NEGATIVE_OTHER
IDX = {c: i for i, c in enumerate(CLASSES)}
REV_PERM = [IDX[REVERSE[c]] for c in CLASSES]  # REV_PERM[k] = index of the reversed label of class k


def permute_reverse(x: torch.Tensor) -> torch.Tensor:
    """Reindex the class axis (last) so entry k holds the entry of REVERSE[class k]."""
    return x[..., torch.tensor(REV_PERM, device=x.device)]


def consistency_kl(logits_ab: torch.Tensor, logits_ba: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of KL(P(f(a,b)) || permute(P(f(b,a)))). TRAINING ONLY (needs both orders of a training pair)."""
    logp = F.log_softmax(logits_ab.float(), -1)
    logq = permute_reverse(F.log_softmax(logits_ba.float(), -1))
    return (logp.exp() * (logp - logq)).sum(-1).mean()


class _Base(nn.Module):
    def __init__(self, encoder: nn.Module, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.encoder, self.hidden = encoder, hidden
        self.drop = nn.Dropout(dropout)
        self.pool = "cls"  # "mean" = masked mean over tokens (used for the e5 encoder, C1b); set by run.build_model

    def pooled(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(**enc).last_hidden_state
        if self.pool == "mean":
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            return self.drop((h * m).sum(1) / m.sum(1).clamp(min=1))
        return self.drop(h[:, 0])


class PlainClassifier(_Base):
    arm = "plain"
    reverses_internally = False

    def __init__(self, encoder, hidden, dropout=0.1):
        super().__init__(encoder, hidden, dropout)
        self.head = nn.Linear(hidden, len(CLASSES))

    def logits(self, enc_ab, enc_ba=None):
        """Single pass over (a,b) only."""
        return self.head(self.pooled(enc_ab))

    def train_logits(self, enc_both: dict[str, torch.Tensor], n: int):
        """enc_both = the n (a,b) sequences followed by the n (b,a) sequences, one forward pass."""
        z = self.head(self.pooled(enc_both))
        return z[:n], z[n:]


class AntiClassifier(_Base):
    arm = "anti"
    reverses_internally = True  # RULE-1 GRAY ZONE

    def __init__(self, encoder, hidden, dropout=0.1):
        super().__init__(encoder, hidden, dropout)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))  # [EQUIVALENCE, NEGATIVE_OTHER]
        self.w = nn.Linear(hidden, 1, bias=False)

    def _from(self, h_ab, h_ba):
        s, d = h_ab + h_ba, h_ab - h_ba
        f = self.w(d).squeeze(-1)
        e = self.mlp(s)
        out = torch.zeros(h_ab.shape[0], len(CLASSES), dtype=e.dtype, device=e.device)
        out[:, IDX["FORWARD_ENTAILMENT"]] = f
        out[:, IDX["BACKWARD_ENTAILMENT"]] = -f
        out[:, IDX["EQUIVALENCE"]] = e[:, 0]
        out[:, IDX["NEGATIVE_OTHER"]] = e[:, 1]
        return out

    def logits(self, enc_ab, enc_ba):
        """Both orders of the instance's own phrases (shared weights)."""
        n = enc_ab["input_ids"].shape[0]
        both = {k: _pad_cat(enc_ab[k], enc_ba[k]) for k in enc_ab}
        h = self.pooled(both)
        return self._from(h[:n], h[n:])

    def train_logits(self, enc_both, n):
        h = self.pooled(enc_both)
        ab, ba = self._from(h[:n], h[n:]), self._from(h[n:], h[:n])
        return ab, ba


def _pad_cat(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    w = max(x.shape[1], y.shape[1])
    pad = lambda t: F.pad(t, (0, w - t.shape[1]))
    return torch.cat([pad(x), pad(y)], 0)


def unit_loss(model: _Base, enc_both, n: int, y_ab: torch.Tensor, lam: float) -> tuple[torch.Tensor, dict]:
    """Loss for n training units (an ordered pair (a,b) with label y_ab; its reverse view carries REVERSE[y_ab]).

    Plain: 0.5*(CE(ab,y) + CE(ba,rev y)) + lam*KL.  Anti: CE(ab,y) (the (b,a) logits are a permutation of the (a,b) ones).
    """
    lab, lba = model.train_logits(enc_both, n)
    ce_ab = F.cross_entropy(lab.float(), y_ab)
    if model.arm == "anti":
        return ce_ab, {"ce": ce_ab.item(), "kl": 0.0}
    y_ba = torch.tensor(REV_PERM, device=y_ab.device)[y_ab]
    ce = 0.5 * (ce_ab + F.cross_entropy(lba.float(), y_ba))
    kl = consistency_kl(lab, lba)
    return ce + lam * kl, {"ce": ce.item(), "kl": kl.item()}
