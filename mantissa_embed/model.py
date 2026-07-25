"""Embedder: a CNN trunk trained by metric learning (contrastive / triplet).

Same custom training loop as the rest of the family (mantissa_cnn.Sequential,
mantissa_autoencoder.Autoencoder), with the classifier/regression head swapped
for a metric loss over embeddings:

- Shuffled mini-batches (seeded ``np.random.default_rng``), plain SGD.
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

Data contract: X is NCHW float32 (the datasets module gives [0, 1]); y is
integer class ids, used only to decide which samples are "same" and which are
"different" — the embedding itself is trained without ever seeing a class
*name*, which is the point of metric learning.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn import _numpy_backend
from mantissa_cnn._engine import cnn_engine   # CNN feature gate: the trunk uses Conv2D

from .losses import contrastive_loss_grad, triplet_loss_grad

__all__ = ["Embedder"]

_DEFAULT_MARGIN = {"triplet": 0.2, "contrastive": 1.0}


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
                 seed: int = 0, backend: str = "mantissa"):
        if loss not in _DEFAULT_MARGIN:
            raise ValueError(f"loss must be 'triplet' or 'contrastive', got {loss!r}")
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
            lr: float = 0.01, verbose: bool = False):
        """Train the embedding by metric learning on labeled images.

        Labels ``y`` are used only to sample same/different pairs (contrastive)
        or (anchor, positive, negative) triples (triplet) — one pair/triple per
        anchor per batch, sampled from the whole training set.
        """
        X = self._check(X, name="X")
        y = np.ascontiguousarray(y, dtype=np.int64).ravel()
        n = len(X)
        if len(y) != n:
            raise ValueError(f"X has {n} samples but y has {len(y)}")
        if not self._built:
            self.build(X.shape[1:])

        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("metric learning needs at least 2 classes in y")
        pos_pool = {int(c): np.flatnonzero(y == c) for c in classes}
        neg_pool = {int(c): np.flatnonzero(y != c) for c in classes}
        for c in classes:
            if len(pos_pool[int(c)]) < 2:
                raise ValueError(f"class {int(c)} has <2 samples — cannot form a "
                                 f"positive pair")

        backend = self._backend
        layers = self.layers
        bs = min(int(batch_size), n)
        self.history_ = {"loss": []}

        for epoch in range(int(epochs)):
            order = self._rng.permutation(n)
            loss_sum = 0.0
            count = 0
            for start in range(0, n, bs):
                a_idx = order[start:start + bs]
                ya = y[a_idx]
                pos = self._sample(pos_pool, ya, classes)
                neg = self._sample(neg_pool, ya, classes)

                if self.loss == "triplet":
                    batch = np.concatenate([X[a_idx], X[pos], X[neg]])
                    Z = self._forward(batch, layers, backend)
                    t = len(a_idx)
                    loss, dZa, dZp, dZn = triplet_loss_grad(
                        Z[:t], Z[t:2 * t], Z[2 * t:], self.margin)
                    dZ = np.concatenate([dZa, dZp, dZn])
                else:  # contrastive
                    same = (self._rng.random(len(a_idx)) < 0.5)
                    b_idx = np.where(same, pos, neg)
                    batch = np.concatenate([X[a_idx], X[b_idx]])
                    Z = self._forward(batch, layers, backend)
                    p = len(a_idx)
                    loss, dZa, dZb = contrastive_loss_grad(
                        Z[:p], Z[p:], same, self.margin)
                    dZ = np.concatenate([dZa, dZb])

                grad = np.ascontiguousarray(dZ, dtype=np.float32)
                for i in range(len(layers) - 1, -1, -1):
                    grad = layers[i].backward(grad, backend, need_dx=i > 0)
                for layer in layers:           # after ALL grads: dX of layer i
                    layer.step(backend, lr)    # depends on its pre-step params

                loss_sum += loss * len(a_idx)
                count += len(a_idx)

            self.history_["loss"].append(loss_sum / count)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  "
                      f"loss {self.history_['loss'][-1]:.6f}")
        return self

    def _sample(self, pool, ya, classes):
        """One index per anchor drawn (with replacement) from ``pool[label]``
        — the same-class pool for positives, the complement pool for
        negatives. Vectorized per class (there are only a handful)."""
        out = np.empty(len(ya), dtype=np.int64)
        for c in classes:
            mask = ya == c
            m = int(mask.sum())
            if m:
                out[mask] = self._rng.choice(pool[int(c)], size=m)
        return out

    # -- inference ------------------------------------------------------------

    def embed(self, X):
        """Embedding vectors for images X, shape (n, embed_dim_)."""
        self._require_built()
        X = self._check(X, expect=self.in_shape_, name="X")
        return self._embed_batched(X)

    def retrieve(self, query, gallery, k: int = 5):
        """k nearest gallery items to each query in embedding space.

        ``query`` is one image ``(c, h, w)`` or a batch ``(nq, c, h, w)``;
        ``gallery`` is a batch of images ``(m, c, h, w)``. Either may instead
        be a pre-computed embedding matrix ``(., embed_dim_)`` — handy when the
        gallery is fixed across many queries. Returns ``(indices, distances)``,
        each ``(k,)`` for a single query or ``(nq, k)`` for a batch, sorted
        nearest-first by Euclidean distance.
        """
        self._require_built()
        single = (np.ndim(query) == len(self.in_shape_))     # one image, no batch axis
        Q = self._as_embeddings(query if not single else np.asarray(query)[None])
        G = self._as_embeddings(gallery)
        k = min(int(k), G.shape[0])

        # ||q - g||^2 = |q|^2 + |g|^2 - 2 q.g ; argpartition for the k smallest.
        d2 = (np.sum(Q * Q, axis=1, keepdims=True)
              + np.sum(G * G, axis=1)[None, :]
              - 2.0 * Q @ G.T)                            # (nq, m)
        np.maximum(d2, 0.0, out=d2)
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        rows = np.arange(Q.shape[0])[:, None]
        order = np.argsort(d2[rows, part], axis=1)
        idx = part[rows, order]
        dist = np.sqrt(d2[rows, idx])
        if single:
            return idx[0], dist[0]
        return idx, dist

    def verify(self, a, b, threshold=None):
        """Euclidean distance between embeddings of ``a`` and ``b`` (lower =
        more likely the same identity). ``a``/``b`` are single images or equal-
        length batches. With ``threshold`` given, returns a boolean "same"
        decision (``distance <= threshold``) instead of the distance.
        """
        self._require_built()
        Za = self._as_embeddings(a)
        Zb = self._as_embeddings(b)
        dist = np.sqrt(np.maximum(np.sum((Za - Zb) ** 2, axis=1), 0.0))
        out = dist if threshold is None else (dist <= float(threshold))
        return out[0] if out.shape[0] == 1 else out

    # -- internals ------------------------------------------------------------

    def _as_embeddings(self, A):
        """Coerce images (2, 3 or 4-D) or a ready (., embed_dim_) matrix to a
        2-D embedding batch."""
        A = np.asarray(A, dtype=np.float32)
        if A.ndim == 2 and A.shape[1] == self.embed_dim_:
            return A                                    # already embeddings
        if A.ndim == len(self.in_shape_):
            A = A[None]                                 # single image -> batch
        return self._embed_batched(self._check(A, expect=self.in_shape_))

    def _embed_batched(self, X, chunk: int = 256):
        out = np.empty((len(X), self.embed_dim_), dtype=np.float32)
        for s in range(0, len(X), chunk):
            h = X[s:s + chunk]                          # contiguous slice view
            for layer in self.layers:
                h = layer.forward(h, self._backend)
            out[s:s + chunk] = h                        # copy out: scratch is reused
        return out

    @staticmethod
    def _forward(batch, layers, backend):
        out = np.ascontiguousarray(batch, dtype=np.float32)
        for layer in layers:
            out = layer.forward(out, backend)
        return out

    def _require_built(self):
        if not self._built:
            raise RuntimeError("model has no parameters — call build(in_shape) or fit() first")

    def _check(self, X, expect=None, name="X"):
        X = np.ascontiguousarray(X, dtype=np.float32)
        want_ndim = 1 + (len(expect) if expect is not None else 3)
        if X.ndim != want_ndim:
            raise ValueError(f"{name} must have shape (n,) + {expect or '(c, h, w)'} "
                             f"float32, got ndim={X.ndim}")
        if expect is not None and tuple(X.shape[1:]) != tuple(expect):
            raise ValueError(f"{name} has sample shape {tuple(X.shape[1:])}, "
                             f"expected {tuple(expect)}")
        return X
