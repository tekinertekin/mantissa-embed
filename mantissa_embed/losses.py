"""Metric-learning losses, computed in numpy: contrastive and triplet.

Both are memory-bound elementwise reductions over a batch of embeddings — one
subtract, one square-sum per row — so numpy is the right tool; the convolution
trunk that produced the embeddings still runs in the C engine (see
:mod:`mantissa_embed.model`). Each returns the scalar loss and the per-row
gradient(s) of that loss w.r.t. its embedding input(s), already scaled by
1/batch so one learning rate works regardless of how many pairs/triplets a
batch forms.

Convention: distances are plain Euclidean. Contrastive uses the distance
itself; triplet uses the squared distance, following each paper.
"""
from __future__ import annotations

import numpy as np

__all__ = ["contrastive_loss_grad", "triplet_loss_grad", "semi_hard_negatives",
           "l2_normalize", "l2_normalize_grad"]

_EPS = np.float32(1e-8)


def contrastive_loss_grad(Za, Zb, same, margin: float = 1.0):
    """Contrastive loss over a batch of pairs (Hadsell, Chopra & LeCun, 2006,
    "Dimensionality Reduction by Learning an Invariant Mapping", CVPR).

    For each pair with Euclidean distance ``d = ||Za - Zb||``:
    similar pairs (``same == 1``) pay ``d**2``; dissimilar pairs pay
    ``max(margin - d, 0)**2`` — pulled together, or pushed apart until at
    least ``margin`` away. Returns ``(loss, dZa, dZb)``; ``dZb == -dZa`` since
    the loss sees only the difference ``Za - Zb``.
    """
    Za = np.asarray(Za, dtype=np.float32)
    Zb = np.asarray(Zb, dtype=np.float32)
    same = np.asarray(same, dtype=np.float32).reshape(-1, 1)
    n = Za.shape[0]

    diff = Za - Zb                                   # (n, d)
    d = np.sqrt(np.sum(diff * diff, axis=1, keepdims=True) + _EPS)   # (n, 1)
    hinge = np.maximum(margin - d, 0.0)              # dissimilar push term

    per = same * (d * d) + (1.0 - same) * (hinge * hinge)
    loss = float(np.sum(per)) / n

    # d(d**2)/dZa = 2*diff ; d(hinge**2)/dZa = -2*hinge*diff/d (when hinge>0)
    g = same * 2.0 * diff - (1.0 - same) * 2.0 * hinge * diff / d
    dZa = (g / n).astype(np.float32)
    return loss, dZa, -dZa


def triplet_loss_grad(Za, Zp, Zn, margin: float = 0.2):
    """Triplet loss over a batch of (anchor, positive, negative) triples
    (Schroff, Kalenichenko & Philbin, 2015, "FaceNet: A Unified Embedding for
    Face Recognition and Clustering", CVPR).

    With squared Euclidean distances ``d_ap = ||Za - Zp||**2`` and
    ``d_an = ||Za - Zn||**2``, each triple pays
    ``max(d_ap - d_an + margin, 0)`` — the anchor is pulled toward its
    positive and pushed off its negative until the negative is at least
    ``margin`` farther than the positive. Non-violating triples contribute no
    loss and no gradient. Returns ``(loss, dZa, dZp, dZn)``.
    """
    Za = np.asarray(Za, dtype=np.float32)
    Zp = np.asarray(Zp, dtype=np.float32)
    Zn = np.asarray(Zn, dtype=np.float32)
    n = Za.shape[0]

    d_ap = np.sum((Za - Zp) ** 2, axis=1, keepdims=True)
    d_an = np.sum((Za - Zn) ** 2, axis=1, keepdims=True)
    viol = d_ap - d_an + margin
    active = (viol > 0.0).astype(np.float32)         # (n, 1)
    loss = float(np.sum(np.maximum(viol, 0.0))) / n

    # gradients of (d_ap - d_an) on active rows, scaled by 1/n:
    #   dZa = 2(Za-Zp) - 2(Za-Zn) = 2(Zn-Zp)
    #   dZp = -2(Za-Zp) ;  dZn =  2(Za-Zn)
    s = (active * (2.0 / n)).astype(np.float32)
    dZa = s * (Zn - Zp)
    dZp = s * (Zp - Za)
    dZn = s * (Za - Zn)
    return loss, dZa.astype(np.float32), dZp.astype(np.float32), dZn.astype(np.float32)


def semi_hard_negatives(Za, Zp, ya):
    """For each (anchor, positive) pair, a negative from the same batch: the
    nearest one that is still farther from the anchor than the positive is, or
    the farthest one if there is none (Schroff et al., 2015, section 3.2).

    Returns row numbers into the stacked batch ``[Za, Zp]``. An anchor whose
    batch holds no other class gets its own positive, for which the triplet
    gradient is zero.
    """
    t = len(ya)
    Z = np.concatenate([Za, Zp])
    # |a - z|^2 = |a|^2 + |z|^2 - 2 a.z, so that no (t, 2t, dim) array is needed
    n2 = np.einsum("ij,ij->i", Z, Z)
    with np.errstate(all="ignore"):          # numpy 2.0 on Accelerate: false alarms
        d2 = n2[:t, None] + n2 - 2.0 * (Za @ Z.T)                     # (t, 2t)
    is_negative = ya[:, None] != np.concatenate([ya, ya])[None, :]
    d_ap = d2[np.arange(t), t + np.arange(t)][:, None]

    beyond = is_negative & (d2 > d_ap)
    nearest_beyond = np.where(beyond, d2, np.inf).argmin(axis=1)
    farthest = np.where(is_negative, d2, -np.inf).argmax(axis=1)
    rows = np.where(beyond.any(axis=1), nearest_beyond, farthest)
    return np.where(is_negative.any(axis=1), rows, t + np.arange(t))


def l2_normalize(Z):
    """Rows scaled to length 1, and the lengths they had."""
    norms = np.sqrt(np.sum(Z * Z, axis=1, keepdims=True) + _EPS)
    return Z / norms, norms


def l2_normalize_grad(dU, U, norms):
    """Gradient with respect to Z, given the one with respect to U = Z/|Z|:
    the part of dU along U cannot change a unit vector's length, so it drops."""
    return (dU - np.sum(dU * U, axis=1, keepdims=True) * U) / norms
