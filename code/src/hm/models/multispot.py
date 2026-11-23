"""Proposed model M: unified multi-spot, multi-task network over frozen recording embeddings.

Input per patient: a (4, D) tensor of recording embeddings in fixed spot order AV, PV, TV, MV
(repeated recordings at a spot averaged), plus a (4,) mask of which spots were recorded.

    spot embedding -> + learned location embedding -> MLP projector (d) -> per-spot vectors h_s
    pooling over recorded spots: gated attention (Ilse et al. 2018) or masked mean (ablation)
    patient vector z -> presence head (3) + one head per attribute task
    location head: one score per recorded spot from h_s (softmax over recorded spots)
    audibility head (optional, D30): one logit per spot from h_s, 'murmur heard at this spot'

Kept deliberately small (~0.1M trainable parameters) because there are only ~570 children.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4  # large negative for masked softmax (safe in float32)


class GatedAttentionPool(nn.Module):
    def __init__(self, d: int, h: int = 32):
        super().__init__()
        self.V = nn.Linear(d, h)
        self.U = nn.Linear(d, h)
        self.w = nn.Linear(h, 1)

    def forward(self, H, mask):
        a = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))).squeeze(-1)  # (B, S)
        a = a.masked_fill(~mask, NEG)
        att = torch.softmax(a, dim=1)
        return (att.unsqueeze(-1) * H).sum(1), att


class MeanPool(nn.Module):
    def forward(self, H, mask):
        m = mask.float()
        att = m / m.sum(1, keepdim=True).clamp(min=1)
        return (att.unsqueeze(-1) * H).sum(1), att


class MultiSpotNet(nn.Module):
    def __init__(self, in_dim: int, task_classes: dict[str, int], n_spots: int = 4, d: int = 64,
                 dropout: float = 0.3, pooling: str = "attention", location_head: bool = True,
                 audibility_head: bool = False):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)  # per-vector normalisation: no dataset statistics involved
        self.spot_emb = nn.Parameter(torch.zeros(n_spots, in_dim))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, d), nn.GELU())
        self.pool = GatedAttentionPool(d) if pooling == "attention" else MeanPool()
        self.heads = nn.ModuleDict({t: nn.Linear(d, k) for t, k in task_classes.items()})
        self.loc_head = nn.Linear(d, 1) if location_head else None
        self.aud_head = nn.Linear(d, 1) if audibility_head else None
        self.drop = nn.Dropout(dropout)

    def forward(self, X, mask):
        H = self.proj(self.in_norm(X) + self.spot_emb)          # (B, S, d)
        z, att = self.pool(H, mask)
        z = self.drop(z)
        out = {t: head(z) for t, head in self.heads.items()}
        if self.loc_head is not None:
            out["location"] = self.loc_head(H).squeeze(-1).masked_fill(~mask, NEG)
        if self.aud_head is not None:
            out["audible"] = self.aud_head(H).squeeze(-1)  # (B, S) logits; masked in the loss
        out["attention"] = att
        return out


def masked_ce(logits, target, weight=None):
    """Cross-entropy over patients whose label for this task is known (target >= 0).

    Missing labels are encoded as -1 and contribute nothing — they are never turned into a class.
    """
    keep = target >= 0
    if keep.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[keep], target[keep], weight=weight)


def focal_ce(logits, target, weight=None, gamma: float = 2.0):
    keep = target >= 0
    if keep.sum() == 0:
        return logits.sum() * 0.0
    lp = F.log_softmax(logits[keep], -1)
    t = target[keep]
    lpt = lp.gather(1, t[:, None]).squeeze(1)
    loss = -((1 - lpt.exp()) ** gamma) * lpt
    if weight is not None:
        loss = loss * weight[t]
        return loss.sum() / weight[t].sum()
    return loss.mean()


def masked_bce(logits, target, mask, pos_weight=None):
    """BCE over (patient, spot) entries with a known label (target >= 0) at a recorded spot (D30)."""
    keep = (target >= 0) & mask
    if keep.sum() == 0:
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[keep], target[keep].float(), pos_weight=pos_weight)
