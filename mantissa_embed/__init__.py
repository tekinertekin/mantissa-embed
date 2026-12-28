"""mantissa-embed: CNN metric learning on the mantissa C engine, built on
mantissa-nn and mantissa-cnn.

>>> from mantissa_embed import Embedder, models
>>> from mantissa_cnn import datasets
>>> Xtr, ytr, Xte, yte = datasets.subset("mnist", 4000, 1000, seed=0)
>>> emb = Embedder(models.small_cnn_embedder(embed_dim=16), loss="triplet")
>>> emb.fit(Xtr, ytr, epochs=5, batch_size=64, lr=0.05)
>>> idx, dist = emb.retrieve(Xte[0], Xte[1:], k=5)   # 5 nearest neighbours
>>> emb.recall_at_k(Xte, yte, k=1)

The shared base (Dense/Flatten layers, both backends) comes from mantissa-nn;
the convolution and pooling layers and the image datasets come from
mantissa-cnn. This package adds the metric losses (contrastive, triplet), an
``Embedder`` that trains a trunk with them, and a small-CNN trunk factory. The
public API is fit / embed / retrieve / verify — similarity, retrieval and
verification from learned image embeddings.
"""
try:
    import mantissa_cnn  # noqa: F401  (Conv2D/MaxPool2D; pulls the mantissa-nn base)
except ImportError:
    raise ImportError(
        "mantissa-cnn is not installed — run: pip install mantissa-cnn"
    ) from None

from .losses import (contrastive_loss_grad, semi_hard_negatives,
                     triplet_loss_grad)
from .model import Embedder
from . import models

__version__ = "0.2.0"
__all__ = ["Embedder", "contrastive_loss_grad", "triplet_loss_grad",
           "semi_hard_negatives", "models", "__version__"]
