"""Recall@1 of the embeddings, on digits seen in training and on unseen ones.

Three runs per dataset, each holding out three other classes. "raw pixels" is
the nearest neighbour search with no network at all.

    MANTISSA_CNN_DATA=../cnn/data python examples/recall.py [mnist|fashion_mnist]
"""
import sys

import numpy as np

from mantissa_cnn import datasets
from mantissa_embed import Embedder, models

SETUPS = {
    "triplet, random negatives": dict(loss="triplet"),
    "triplet, semi-hard, normalized": dict(loss="triplet", normalize=True,
                                           negatives="semi-hard"),
    "contrastive": dict(loss="contrastive"),
}
HELD_OUT = [(0, 1, 2), (3, 4, 5), (7, 8, 9)]


def recall_at_1(Z, y):
    """The nearest other row by distance: does it have the same label?"""
    Z = Z.reshape(len(Z), -1).astype(np.float64)
    sq = (Z * Z).sum(axis=1)
    d2 = sq[:, None] + sq - 2.0 * Z @ Z.T
    np.fill_diagonal(d2, np.inf)
    return float((y[d2.argmin(axis=1)] == y).mean())


def main(name):
    scores = {"raw pixels": []}
    for seed, unseen in enumerate(HELD_OUT):
        Xtr, ytr, Xte, yte = datasets.subset(name, 6000, 2000, seed)
        train = ~np.isin(ytr, unseen)
        new = np.isin(yte, unseen)
        scores["raw pixels"].append([recall_at_1(Xte[m], yte[m]) for m in (~new, new)])
        for label, setup in SETUPS.items():
            emb = Embedder(models.small_cnn_embedder(embed_dim=16), seed=seed, **setup)
            emb.fit(Xtr[train], ytr[train], epochs=8, batch_size=64, lr=0.05)
            scores.setdefault(label, []).append(
                [emb.recall_at_k(Xte[m], yte[m]) for m in (~new, new)])
    print(f"{name}: recall@1, mean ± sd of {len(HELD_OUT)} runs")
    for label, runs in scores.items():
        m, sd = np.mean(runs, axis=0), np.std(runs, axis=0, ddof=1)
        print(f"  {label:32} seen {m[0]:.3f} ±{sd[0]:.3f}   "
              f"unseen {m[1]:.3f} ±{sd[1]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mnist")
