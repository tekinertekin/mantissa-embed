"""Train an image embedding by metric learning, then show what it learned.

Trains a small CNN trunk on an MNIST subset with the triplet loss and the
mantissa C engine, then produces the two figures a metric-learning package is
judged by:

  assets/embedding_manifold.png  — a 2-D PCA scatter of the test embeddings,
                                   coloured by true digit: clusters = the
                                   embedding separates the classes it was never
                                   told the names of.
  assets/retrieval_gallery.png   — a few query digits, each with its k nearest
                                   neighbours in embedding space (green border
                                   = same digit, i.e. a correct retrieval).

    python examples/embeddings_demo.py
"""
import os
import warnings
os.environ.setdefault("MPLBACKEND", "Agg")

# numpy 2.x on Apple Accelerate emits spurious FPE RuntimeWarnings from the
# BLAS matmul kernel even on finite inputs (the PCA projection, the retrieval
# distance matmul). Documented family-wide; filtered here so the demo output
# is clean.
warnings.filterwarnings("ignore", message=".*encountered in matmul",
                        category=RuntimeWarning)

# Datasets are mantissa-cnn's. Point the loader at whichever data/ we can find:
# a local ./data, else the sibling cnn checkout's data/ (the dev layout).
_here = os.path.dirname(os.path.abspath(__file__))
if "MANTISSA_CNN_DATA" not in os.environ:
    for _cand in (os.path.join(_here, os.pardir, "data"),
                  os.path.join(_here, os.pardir, os.pardir, "cnn", "data")):
        if os.path.isdir(os.path.join(_cand, "mnist")):
            os.environ["MANTISSA_CNN_DATA"] = os.path.abspath(_cand)
            break

import numpy as np
import matplotlib.pyplot as plt

from mantissa_cnn import datasets
from mantissa_embed import Embedder, models


def pca_2d(Z):
    """Project (n, d) embeddings onto their top-2 principal components."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    return Zc @ Vt[:2].T


def main():
    datasets.download("mnist")                       # idempotent
    Xtr, ytr, Xte, yte = datasets.subset("mnist", n_train=6000, n_test=2000, seed=0)

    emb = Embedder(models.small_cnn_embedder(embed_dim=16), loss="triplet",
                   seed=0)
    print(emb.build(Xtr.shape[1:]).summary())
    emb.fit(Xtr, ytr, epochs=8, batch_size=64, lr=0.05, verbose=True)
    losses = emb.history_["loss"]
    print(f"triplet loss: {losses[0]:.6f} -> {losses[-1]:.6f}  "
          f"({'decreased' if losses[-1] < losses[0] else 'DID NOT decrease'})")

    Zte = emb.embed(Xte)
    print(f"embedded {len(Zte)} test images -> {Zte.shape}")

    assets = os.path.join(_here, os.pardir, "assets")
    os.makedirs(assets, exist_ok=True)

    # -- Figure 1: embedding manifold (2-D PCA scatter, coloured by digit) -----
    P = pca_2d(Zte)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    sc = ax.scatter(P[:, 0], P[:, 1], c=yte, cmap="tab10", s=6, alpha=0.7,
                    vmin=-0.5, vmax=9.5)
    cb = fig.colorbar(sc, ax=ax, ticks=range(10))
    cb.set_label("true digit")
    ax.set_title("mantissa-embed — MNIST test embeddings (2-D PCA)\n"
                 "trained by triplet loss; colour is the label, never seen by the loss",
                 fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    out1 = os.path.join(assets, "embedding_manifold.png")
    fig.savefig(out1, dpi=130, bbox_inches="tight")
    print("saved", out1)

    # -- Figure 2: retrieval gallery (query + k nearest neighbours) ------------
    k = 5
    # pick a few queries of distinct digits from the front of the test set
    q_pos, seen = [], set()
    for i in range(len(Xte)):
        d = int(yte[i])
        if d not in seen:
            q_pos.append(i); seen.add(d)
        if len(q_pos) == 5:
            break
    gallery = Xte                                    # search the whole test set
    fig2, axes = plt.subplots(len(q_pos), k + 1, figsize=(1.15 * (k + 1),
                                                          1.15 * len(q_pos)))
    for r, qi in enumerate(q_pos):
        idx, dist = emb.retrieve(Xte[qi], Zte, k=k + 1)   # +1: skip the query itself
        neigh = [j for j in idx if j != qi][:k]
        axes[r, 0].imshow(Xte[qi, 0], cmap="gray")
        axes[r, 0].set_ylabel(f"query {int(yte[qi])}", fontsize=9)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("query", fontsize=9)
        for c, j in enumerate(neigh, start=1):
            ax = axes[r, c]
            ax.imshow(Xte[j, 0], cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            correct = int(yte[j]) == int(yte[qi])
            for sp in ax.spines.values():
                sp.set_color("limegreen" if correct else "crimson")
                sp.set_linewidth(2.2)
            if r == 0:
                ax.set_title(f"NN {c}", fontsize=9)
    fig2.suptitle("Nearest neighbours in embedding space "
                  "(green = same digit)", fontsize=11)
    fig2.tight_layout()
    out2 = os.path.join(assets, "retrieval_gallery.png")
    fig2.savefig(out2, dpi=130, bbox_inches="tight")
    print("saved", out2)


if __name__ == "__main__":
    main()
