"""Embedder: a CNN trunk trained by metric learning (contrastive / triplet).

Same custom training loop as the rest of the family (mantissa_cnn.Sequential,
mantissa_autoencoder.Autoencoder), with the classifier/regression head swapped
for a metric loss over embeddings:

- Shuffled mini-batches (seeded ``np.random.default_rng``), SGD, optionally
  with momentum.
- Each batch forms pairs (contrastive) or triplets (triplet) from the labels,
  then uses the family's one clean trick: the two/three legs of every
  pair/triplet are STACKED into a single batch, pushed through the trunk in
  ONE forward pass, the loss + per-row gradient are computed in numpy (see
  :mod:`mantissa_embed.losses`), and that gradient is seeded straight into the
  backward chain — one backward, then ``step`` every layer. No second forward,
  no shared-weight bookkeeping: a Siamese/triplet network is just one network
  run on a stacked batch.
- The trunk's convolutions run in the C engine (or the numpy backend); only
  the metric loss — a memory-bound reduction over embedding vectors — is numpy.

Data contract: X is NCHW, float32 or uint8 images (divided by 255 batch by
batch); y holds class ids, used only to decide which samples are "same" and which are
"different" — the embedding itself is trained without ever seeing a class
*name*, which is the point of metric learning.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn import _numpy_backend
from mantissa_nn.batches import (as_samples, check_diverged, check_finite, gather,
                                 infer)
from mantissa_nn.layers import share_scratch
from mantissa_nn.optim import make_optimizer
from mantissa_cnn._engine import cnn_engine   # CNN feature gate: the trunk uses Conv2D

from .losses import (contrastive_loss_grad, l2_normalize, l2_normalize_grad,
                     semi_hard_negatives, triplet_loss_grad)

__all__ = ["Embedder"]

_DEFAULT_MARGIN = {"triplet": 0.2, "contrastive": 1.0}
_MAX_BLOCK = 1 << 20        # distances held at once by retrieve(): 8 MiB


class _PairSampler:
    """Draws partners for given anchors: another sample of the same class, or
    any sample of a different one, uniformly.

    Works on the sample numbers sorted by class, where a class is one run:
    ``n`` numbers in total, however many classes there are.
    """

    def __init__(self, y, rng):
        _, cls, counts = np.unique(y, return_inverse=True, return_counts=True)
        cls = cls.ravel()
        if len(counts) < 2:
            raise ValueError("metric learning needs at least 2 classes in y")
        if counts.min() < 2:
            raise ValueError(f"class {y[cls == counts.argmin()][0]} has <2 "
                             f"samples — cannot form a positive pair")
        self._rng = rng
        self._sorted = np.argsort(cls, kind="stable")
        self._start = (np.cumsum(counts) - counts)[cls]     # of the own run
        self._count = counts[cls]
        self._place = np.empty(len(y), dtype=np.int64)      # in the sorted order
        self._place[self._sorted] = np.arange(len(y))

    def positives(self, anchors):
        start, count = self._start[anchors], self._count[anchors]
        pick = start + self._rng.integers(0, count - 1)
        pick += pick >= self._place[anchors]                # step over itself
        return self._sorted[pick]

    def negatives(self, anchors):
        start, count = self._start[anchors], self._count[anchors]
        pick = self._rng.integers(0, len(self._sorted) - count)
        pick += np.where(pick >= start, count, 0)           # step over the run
        return self._sorted[pick]


class Embedder:
    """A convolutional trunk that maps images to embedding vectors, trained so
    that same-class images land close and different-class images land far.

    Parameters
    ----------
    layers : list of Layer
        A Conv2D/MaxPool2D/Flatten/Dense trunk ending in
        ``Dense(embed_dim, act="identity")`` — see
        :func:`mantissa_embed.models.small_cnn_embedder`.
    loss : {"triplet", "contrastive"}
        The metric objective. "triplet" (FaceNet) forms (anchor, positive,
        negative) triples; "contrastive" (Hadsell-Chopra-LeCun) forms
        same/different pairs.
    margin : float, optional
        Loss margin. Defaults to 0.2 for triplet, 1.0 for contrastive.
    negatives : {"random", "semi-hard"}
        How triplets get their negative: any image of another class, or the
        nearest one in the batch that is still farther than the positive
        (FaceNet's choice; it also runs two images per triplet instead of
        three through the trunk). The latter needs normalize=True.
    normalize : bool
        Scale embeddings to length 1, in training and in embed(). Distances
        are then at most 2 and the default margins mean the same for any model.
    seed : int
        Seeds one rng stream for weight init, epoch shuffling and pair/triplet
        sampling — two models with the same seed and backend train identically.
    backend : {"mantissa", "numpy"}
        "mantissa" (default) requires the C engine and raises
        ImportError/RuntimeError with the exact fix otherwise.

    Fitted attributes
    -----------------
    history_ : dict with "loss" (per-epoch mean training loss).
    embed_dim_ : embedding width, i.e. the trunk's output size, after build().
    """

    def __init__(self, layers, loss: str = "triplet", margin=None,
                 seed: int = 0, backend: str = "mantissa",
                 negatives: str = "random", normalize: bool = False):
        if loss not in _DEFAULT_MARGIN:
            raise ValueError(f"loss must be 'triplet' or 'contrastive', got {loss!r}")
        if negatives not in ("random", "semi-hard"):
            raise ValueError(f"negatives must be 'random' or 'semi-hard', "
                             f"got {negatives!r}")
        if negatives == "semi-hard" and loss != "triplet":
            raise ValueError("semi-hard negatives need loss='triplet'")
        if negatives == "semi-hard" and not normalize:
            raise ValueError("semi-hard negatives need normalize=True: without "
                             "it, some seeds map every image to one point")
        if backend == "mantissa":
            tk = cnn_engine()                 # raises with the exact fix
            # mantissa >= 0.2.2: a per-model Session memoizes each buffer's
            # ctypes pointer by identity. Same signatures; older engines just
            # take the plain methods.
            self._backend = tk.session() if hasattr(tk, "session") else tk
        elif backend == "numpy":
            self._backend = _numpy_backend
        else:
            raise ValueError(f"backend must be 'mantissa' or 'numpy', got {backend!r}")
        self.backend = backend
        self.layers = list(layers)
        self.loss = loss
        self.margin = float(margin) if margin is not None else _DEFAULT_MARGIN[loss]
        self.negatives = negatives
        self.normalize = bool(normalize)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._built = False

    # -- construction ---------------------------------------------------------

    def build(self, in_shape):
        """Initialize parameters for input shape (c, h, w). Called by fit()
        automatically; call it yourself to inspect summary() before training."""
        shape = tuple(int(d) for d in in_shape)
        self.in_shape_ = shape
        for layer in self.layers:
            shape = layer.build(shape, self._rng)
        if len(shape) != 1:
            raise ValueError(f"embedder output must be a flat vector, got shape "
                             f"{shape} — end the trunk with Flatten()/Dense(embed_dim)")
        self.embed_dim_ = shape[0]
        share_scratch(self.layers)
        self._built = True
        return self

    def summary(self) -> str:
        """Per-layer output shapes and parameter counts (build() first)."""
        if not self._built:
            raise RuntimeError("summary() needs parameters — call build(in_shape) or fit() first")
        rows = [(type(l).__name__, str(l.out_shape), l.param_count())
                for l in self.layers]
        total = sum(r[2] for r in rows)
        w = max(len(r[0]) for r in rows)
        lines = [f"{'layer':<{w}}  {'out shape':<16}  params",
                 "-" * (w + 26)]
        lines += [f"{name:<{w}}  {shape:<16}  {p:,}" for name, shape, p in rows]
        lines.append(f"embedding dim: {self.embed_dim_}")
        lines.append(f"total params: {total:,}")
        return "\n".join(lines)

    # -- training -------------------------------------------------------------

    def fit(self, X, y, epochs: int = 10, batch_size: int = 32,
            lr: float = 0.01, verbose: bool = False, momentum: float = 0.0,
            optimizer: str = "sgd"):
        """Train the embedding by metric learning on labeled images.

        Labels ``y`` are used only to sample same/different pairs (contrastive)
        or (anchor, positive, negative) triples (triplet) — one pair/triple per
        anchor per batch, sampled from the whole training set.

        optimizer: "sgd", optionally with momentum, or "adam", which wants a
        smaller lr: 0.001 to 0.003.
        """
        X = self._check(X, expect=self.in_shape_ if self._built else None)
        check_finite(X)
        y = np.asarray(y).ravel()
        n = len(X)
        if len(y) != n:
            raise ValueError(f"X has {n} samples but y has {len(y)}")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        sampler = _PairSampler(y, self._rng)
        if not self._built:
            self.build(X.shape[1:])

        backend = self._backend
        layers = self.layers
        bs = min(int(batch_size), n)
        rows = 3 if self.loss == "triplet" and self.negatives == "random" else 2
        # Staging, refilled in place every batch. The epoch's last batch may be
        # shorter; it gets views of the same memory.
        Xb = np.empty((rows * bs,) + self.in_shape_, dtype=np.float32)
        dZ = np.empty((rows * bs, self.embed_dim_), dtype=np.float32)
        tail = rows * (n % bs)
        Xt, dZt = Xb[:tail], dZ[:tail]
        self.history_ = {"loss": []}

        opt = make_optimizer(optimizer, layers, lr, momentum)
        for epoch in range(int(epochs)):
            order = self._rng.permutation(n)
            loss_sum = 0.0
            for start in range(0, n, bs):
                anchors = order[start:start + bs]
                bx, grad = (Xb, dZ) if len(anchors) == bs else (Xt, dZt)
                loss_sum += len(anchors) * self._loss_grad(
                    X, y, anchors, sampler, bx, grad)

                for i in range(len(layers) - 1, -1, -1):
                    grad = layers[i].backward(grad, backend, need_dx=i > 0)
                opt.step(backend)      # after all gradients: dX needs the old weights

            check_diverged(loss_sum, layers, lr)
            self.history_["loss"].append(loss_sum / n)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  "
                      f"loss {self.history_['loss'][-1]:.6f}")
        opt.close()
        return self

    def _loss_grad(self, X, y, anchors, sampler, bx, dZ):
        """Run the anchors and their partners through the trunk; write the
        loss gradient for every row into dZ and return the loss."""
        t = len(anchors)
        same = None
        if self.loss == "contrastive":
            same = self._rng.random(t) < 0.5
            partners = [np.where(same, sampler.positives(anchors),
                                 sampler.negatives(anchors))]
        elif self.negatives == "random":
            partners = [sampler.positives(anchors), sampler.negatives(anchors)]
        else:
            partners = [sampler.positives(anchors)]
        gather(X, np.concatenate([anchors] + partners), bx)

        Z = bx
        for layer in self.layers:
            Z = layer.forward(Z, self._backend)
        if self.normalize:
            Z, norms = l2_normalize(Z)

        if self.loss == "contrastive":
            loss, dZ[:t], dZ[t:] = contrastive_loss_grad(
                Z[:t], Z[t:], same, self.margin)
        elif self.negatives == "random":
            loss, dZ[:t], dZ[t:2 * t], dZ[2 * t:] = triplet_loss_grad(
                Z[:t], Z[t:2 * t], Z[2 * t:], self.margin)
        else:
            neg = semi_hard_negatives(Z[:t], Z[t:], y[anchors])
            loss, dZ[:t], dZ[t:], dZn = triplet_loss_grad(
                Z[:t], Z[t:], Z[neg], self.margin)
            np.add.at(dZ, neg, dZn)            # one row can serve many anchors

        if self.normalize:
            dZ[...] = l2_normalize_grad(dZ, Z, norms)
        return loss

    # -- inference ------------------------------------------------------------

    def embed(self, X):
        """Embedding vectors for images X, shape (n, embed_dim_)."""
        self._require_built()
        X = self._check(X, expect=self.in_shape_)
        check_finite(X)
        Z = infer(self.layers, X, (self.embed_dim_,), self._backend)
        return l2_normalize(Z)[0] if self.normalize else Z

    def retrieve(self, query, gallery, k: int = 5, exclude=None):
        """k nearest gallery items to each query in embedding space.

        ``query`` is one image ``(c, h, w)`` or a batch ``(nq, c, h, w)``;
        ``gallery`` is a batch of images ``(m, c, h, w)``. Either may instead
        be a pre-computed embedding matrix ``(., embed_dim_)`` — handy when the
        gallery is fixed across many queries. ``exclude`` names, for each
        query, one gallery index to leave out: its own, when the queries come
        from the gallery. Returns ``(indices, distances)``, each ``(k,)`` for a
        single query or ``(nq, k)`` for a batch, sorted nearest-first by
        Euclidean distance.
        """
        self._require_built()
        single = np.ndim(query) == len(self.in_shape_)       # no batch axis
        Q = self._as_embeddings(query)
        G = self._as_embeddings(gallery)
        k = min(int(k), len(G) - (exclude is not None))
        if k < 1:
            raise ValueError("retrieve needs k >= 1 and a gallery to search")
        if exclude is not None:
            exclude = np.asarray(exclude, dtype=np.int64).reshape(-1)
            if len(exclude) != len(Q):
                raise ValueError(f"exclude has {len(exclude)} indices for "
                                 f"{len(Q)} queries")

        # |q - g|^2 = |q|^2 + |g|^2 - 2 q.g picks the k smallest. In float64:
        # near duplicates are the difference of two large, almost equal numbers.
        G64 = G.astype(np.float64)
        g2 = np.einsum("ij,ij->i", G64, G64)
        idx = np.empty((len(Q), k), dtype=np.int64)
        dist = np.empty((len(Q), k), dtype=np.float32)
        block = max(1, _MAX_BLOCK // max(len(G), k * self.embed_dim_))
        for s in range(0, len(Q), block):
            q = Q[s:s + block].astype(np.float64)
            rows = np.arange(len(q))[:, None]
            d2 = q @ G64.T
            d2 *= -2.0
            d2 += g2
            d2 += np.einsum("ij,ij->i", q, q)[:, None]
            if exclude is not None:
                d2[rows[:, 0], exclude[s:s + block]] = np.inf
            near = np.argpartition(d2, k - 1, axis=1)[:, :k].copy()
            exact = np.sqrt(((q[:, None, :] - G64[near]) ** 2).sum(axis=2))
            order = np.argsort(exact, axis=1, kind="stable")
            idx[s:s + block] = near[rows, order]
            dist[s:s + block] = exact[rows, order]
        return (idx[0], dist[0]) if single else (idx, dist)

    def recall_at_k(self, X, y, k: int = 1) -> float:
        """Share of the images in X that have at least one image of their own
        class among their k nearest neighbours in X, themselves excluded — the
        usual score of an embedding, best measured on classes that were not in
        training."""
        y = np.asarray(y).ravel()
        Z = self._as_embeddings(X)
        if len(y) != len(Z):
            raise ValueError(f"X has {len(Z)} samples but y has {len(y)}")
        idx, _ = self.retrieve(Z, Z, k=k, exclude=np.arange(len(Z)))
        return float((y[idx] == y[:, None]).any(axis=1).mean())

    def verify(self, a, b, threshold=None):
        """Euclidean distance between embeddings of ``a`` and ``b`` (lower =
        more likely the same identity). ``a``/``b`` are single images or equal-
        length batches. With ``threshold`` given, returns a boolean "same"
        decision (``distance <= threshold``) instead of the distance.
        """
        self._require_built()
        Za = self._as_embeddings(a)
        Zb = self._as_embeddings(b)
        if len(Za) != len(Zb):
            raise ValueError(f"verify compares pairs: got {len(Za)} and "
                             f"{len(Zb)} samples")
        dist = np.sqrt(np.sum((Za - Zb) ** 2, axis=1))
        out = dist if threshold is None else (dist <= float(threshold))
        return out[0] if out.shape[0] == 1 else out

    # -- internals ------------------------------------------------------------

    def _as_embeddings(self, A):
        """One image, a batch of images or a ready (., embed_dim_) matrix, as a
        2-D embedding batch."""
        self._require_built()
        A = np.asarray(A)
        if A.ndim == 2 and A.shape[1] == self.embed_dim_:
            A = A.astype(np.float32, copy=False)
            check_finite(A, "embeddings")
            return A
        if A.ndim == len(self.in_shape_):
            A = A[None]                                 # single image -> batch
        return self.embed(A)

    def _require_built(self):
        if not self._built:
            raise RuntimeError("model has no parameters — call build(in_shape) or fit() first")

    def _check(self, X, expect=None, name="X"):
        X = as_samples(X, uint8_images=True)
        want_ndim = 1 + (len(expect) if expect is not None else 3)
        if X.ndim != want_ndim:
            raise ValueError(f"{name} must have shape (n,) + {expect or '(c, h, w)'} "
                             f", got ndim={X.ndim}")
        if expect is not None and tuple(X.shape[1:]) != tuple(expect):
            raise ValueError(f"{name} has sample shape {tuple(X.shape[1:])}, "
                             f"expected {tuple(expect)}")
        return X
