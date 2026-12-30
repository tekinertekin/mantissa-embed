# mantissa-embed

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Base](https://img.shields.io/badge/base-mantissa--cnn-4B8BBE.svg)](https://github.com/tekinertekin/mantissa-cnn)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**Learning what "similar" means, with a C engine.** A classifier answers *which
class*; an embedder answers *how alike* — it maps each image to a point in a
vector space where same-thing images land close together and different-thing
images land far apart. That single geometry powers similarity search,
verification ("are these two the same?") and retrieval ("show me the nearest
matches").

`mantissa-embed` trains that embedding with **metric learning** — the
contrastive and triplet losses — on top of a
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) trunk: its
Conv2D / MaxPool2D / Flatten / Dense layers, its
[mantissa](https://github.com/tekinertekin/mantissa) C-engine and pure-numpy
backends, and its dataset loaders are reused, not reimplemented. This package
adds only what metric learning needs on top of a classifier: the two losses,
an `Embedder` that trains a trunk with them, and what embeddings buy you —
`embed` / `retrieve` / `verify`, with `recall_at_k` to score them.

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with
small Python packages built on top. Each package sits under the one it depends
on — ⭐ marks where you are, and every other name links to its repo.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - ⭐ **mantissa-embed** — CNN metric learning (image embeddings for similarity & retrieval) *(you are here)*
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit


## New to metric learning?

A classifier learns a fixed set of labels and a decision boundary between them.
Metric learning learns something more basic and more reusable: a **distance**.
It trains the network so that the Euclidean distance between two images'
embeddings *is* a measure of how similar they are — and it does that using only
the relation between examples ("these two are the same kind", "these two are
not"), never a class *name*. Two consequences follow:

- **It can be asked about classes it never trained on.** The loss only ever says
  "closer" or "farther", so the distance exists for any pair of images — the
  basis of face verification, where you cannot retrain for every new person.
  How good it is there depends on how many classes training saw: FaceNet had
  millions of identities. With seven digits it is worse than comparing raw
  pixels; see [Results](#results).
- **One embedding serves many tasks.** Compute it once per image, then:
  *verify* by thresholding a distance, *retrieve* by nearest-neighbour search,
  *cluster* by feeding the vectors to any clustering method.

Two classic losses do the training, and this package implements both:

- **Contrastive loss** works on **pairs**. A same-class pair pays its squared
  distance (pulled together); a different-class pair pays a hinge that is zero
  once the pair is at least a `margin` apart (pushed apart, but only until far
  enough) — Hadsell, Chopra & LeCun (2006), "Dimensionality Reduction by
  Learning an Invariant Mapping", *CVPR*.
- **Triplet loss** works on **triples** of (anchor, positive, negative). It asks
  only that the negative be farther from the anchor than the positive, by at
  least a `margin` — a *relative* constraint, which is often easier to satisfy
  and to scale than pinning absolute distances — Schroff, Kalenichenko &
  Philbin (2015), "FaceNet: A Unified Embedding for Face Recognition and
  Clustering", *CVPR*.

**A Siamese/triplet network is just one network run more than once.** The two
legs of a pair (or three of a triplet) share the *same* weights, so there is no
second network to manage: stack the legs into one batch, run a single forward
pass, compute the loss and its per-row gradient on the resulting embeddings,
and backpropagate that gradient through the one trunk. That is exactly what
`Embedder.fit` does — the same custom forward/loss/backward loop the rest of the
family uses, with a metric loss where the classifier's softmax would be.

## Install

```sh
pip install mantissa-embed
```

For the demo's plots, `pip install "mantissa-embed[viz]"`.

From checkouts: clone [mantissa](https://github.com/tekinertekin/mantissa),
[mantissa-nn](https://github.com/tekinertekin/mantissa-nn),
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) and this repo side
by side, then

```sh
pip install ./mantissa ./mantissa-nn ./mantissa-cnn
pip install -e "./mantissa-embed[viz]"
```

Datasets are read from `./data`, or from the directory in `MANTISSA_CNN_DATA`.

## Quickstart

```sh
# datasets are mantissa-cnn's; nothing downloads implicitly — fetch once:
python -m mantissa_cnn.datasets download mnist
```

```python
from mantissa_cnn import datasets
from mantissa_embed import Embedder, models

Xtr, ytr, Xte, yte = datasets.subset("mnist", 6000, 2000, seed=0)

emb = Embedder(models.small_cnn_embedder(), loss="triplet",
               negatives="semi-hard", normalize=True)
emb.fit(Xtr, ytr, epochs=8, batch_size=64, lr=0.05, verbose=True)

Z = emb.embed(Xte)                       # (2000, 128) embedding vectors
idx, dist = emb.retrieve(Xte[0], Z, k=5, exclude=0)  # 5 nearest to image 0
print(emb.recall_at_k(Z, yte, k=1))      # how often the nearest is the same digit
same = emb.verify(Xte[0], Xte[1], threshold=1.0)   # same identity? (bool)
```

Or compose your own trunk from mantissa-cnn's layers — any Conv/Pool/Flatten
stack ending in `Dense(embed_dim, act="identity")`:

```python
from mantissa_cnn import Conv2D, MaxPool2D, Flatten, Dense
from mantissa_embed import Embedder

emb = Embedder(
    [Conv2D(16, 3, pad=1), MaxPool2D(2), Flatten(), Dense(32)],  # 32-D embedding
    loss="contrastive", margin=1.0, seed=0)
```

## The API

`Embedder(layers, loss="triplet"|"contrastive", margin=None, seed=0,
backend="mantissa", negatives="random"|"semi-hard", normalize=False)`, then:

| method | does | returns |
|---|---|---|
| `fit(X, y, epochs, batch_size, lr, verbose, momentum, optimizer)` | trains the trunk by metric learning; `y` only decides same/different | `self` (`history_["loss"]` per epoch) |
| `embed(X)` | one forward pass, chunked | `(n, embed_dim)` embeddings |
| `retrieve(query, gallery, k, exclude=None)` | k nearest gallery items in embedding space, exact; `exclude` skips one index per query, its own | `(indices, distances)`, nearest-first |
| `recall_at_k(X, y, k)` | share of images with a same-class image among their k nearest | float |
| `verify(a, b, threshold=None)` | embedding distance between `a` and `b`; with `threshold`, a boolean same/different | distance, or bool |

`retrieve` and `verify` accept raw images **or** a pre-computed `(., embed_dim)`
matrix, so a fixed gallery is embedded once and reused across queries.

`negatives="semi-hard"` picks, for each triplet, the nearest image of another
class in the batch that is still farther than the positive (FaceNet, section
3.2). Random negatives soon stop violating the margin and teach nothing. It
needs `normalize=True`: with free lengths, some seeds mapped every image to the
same point.

Deliberately minimal, like the rest of the family: NCHW images (float32 or
uint8), SGD with optional momentum or Adam, the two classic losses, plain
Euclidean distances. No autograd graph, no ANN index. The trunk's convolutions run in C on zero-copy
float32 buffers; the losses are memory-bound reductions over embedding vectors
and honestly stay in numpy (`mantissa_embed.losses`, importable and gradient-
checked on their own). Searching 60,000 embeddings for 2,000 queries adds about
75 MiB; the distance table alone would be 500.

## Results

`small_cnn_embedder` (101,728 parameters, 128-D embedding), 8 epochs on a 6000-image
subset without three of the ten classes. **Recall@1**: for how many test images
is the nearest other one of the same class? Mean and standard deviation of three
runs, each holding out three different classes
(`python examples/recall.py mnist`).

| | MNIST, trained classes | MNIST, held-out | Fashion, trained classes | Fashion, held-out |
|---|---|---|---|---|
| raw pixels, no network | 0.939 ± 0.031 | 0.960 ± 0.019 | 0.800 ± 0.042 | 0.946 ± 0.003 |
| triplet, random negatives | 0.958 ± 0.017 | 0.943 ± 0.032 | 0.789 ± 0.068 | 0.935 ± 0.012 |
| triplet, semi-hard, normalized | **0.978 ± 0.010** | **0.961 ± 0.023** | **0.849 ± 0.055** | **0.951 ± 0.014** |
| contrastive | 0.900 ± 0.043 | 0.905 ± 0.062 | 0.772 ± 0.070 | 0.939 ± 0.014 |

- On classes it trained on, the embedding beats the raw pixels with semi-hard
  negatives, on both datasets, in 128 numbers instead of 784.
- On classes it never saw, it only draws level with raw pixels: the differences
  are smaller than the spread between runs. Seven classes teach the network what
  separates those seven, not what makes images alike in general. (The held-out
  columns are an easier question, three classes instead of seven, so compare down
  a column, not across.)
- The trunk used to have a hidden layer of 64 and an embedding of 16. That was
  worse everywhere with triplets, and worst on unseen classes: 0.871 and 0.909
  instead of 0.961 and 0.951.

The demo trains on all ten digits (`python examples/embeddings_demo.py`). Its
test embeddings, projected to two dimensions:

![MNIST test embeddings, 2-D PCA, coloured by true digit — visible per-digit clusters](https://raw.githubusercontent.com/tekinertekin/mantissa-embed/main/assets/embedding_manifold.png)

And nearest-neighbour retrieval returns same-digit images (green border = a
correct match, i.e. the neighbour's true digit equals the query's):

![retrieval gallery: five query digits, each with its five nearest neighbours in embedding space](https://raw.githubusercontent.com/tekinertekin/mantissa-embed/main/assets/retrieval_gallery.png)

## License

MIT — © Tekin Ertekin. Base package:
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn); engine:
[mantissa](https://github.com/tekinertekin/mantissa) — same author, MIT.
