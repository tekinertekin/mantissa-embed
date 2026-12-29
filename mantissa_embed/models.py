"""Trunk factory: a small convolutional embedding network.

Returns a *layer list* (not a built model) — hand it to
:class:`mantissa_embed.Embedder`, which owns the backend and seeds weight init
at build time. Built the same way as :func:`mantissa_cnn.models.lenet5`: a
Conv/Pool/Flatten/Dense stack, but the head is ``Dense(embed_dim,
act="identity")`` — it emits an embedding vector, not class logits. The metric
loss lives on top of that vector (see :mod:`mantissa_embed.losses`).
"""
from __future__ import annotations

from mantissa_cnn import Conv2D, Dense, Flatten, MaxPool2D

__all__ = ["small_cnn_embedder"]


def small_cnn_embedder(in_shape=(1, 28, 28), embed_dim: int = 128, seed: int = 0):
    """A LeNet-shaped trunk mapping an image to an ``embed_dim`` vector.

    Conv 8@3x3 -> pool -> Conv 16@3x3 -> pool -> Flatten -> Dense(embed_dim).
    relu convolutions (He init), identity embedding head (Glorot init) — the
    metric loss, not a softmax, sits on the head. There is no hidden layer
    between the two: it learned to throw away what the training classes do not
    need, and classes it had never seen paid for that (see the README).

    ``in_shape`` is accepted for symmetry with the family's model factories and
    to document the intended input; the layers infer their shapes at build
    time. ``seed`` is likewise reserved for signature symmetry — weight init is
    seeded by the ``Embedder`` when it builds this list, not here (an unbuilt
    layer carries no randomness).
    """
    return [
        Conv2D(8, 3, pad=1, act="relu"),
        MaxPool2D(2),
        Conv2D(16, 3, pad=1, act="relu"),
        MaxPool2D(2),
        Flatten(),
        Dense(int(embed_dim), act="identity"),
    ]
