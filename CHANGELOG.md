# Changelog

Release notes for **mantissa-embed**, newest first: what changed, what was
measured, what did not work.

---

## v0.2.0 — unreleased

- An image could be drawn as its own positive, a triplet that teaches nothing.
  No longer. Runs with the same seed therefore differ from 0.1.0.
- `negatives="semi-hard"` and `normalize=True`. Recall@1 on trained MNIST
  classes 0.978 against 0.958 for random negatives (three runs each). Semi-hard
  without normalizing collapsed to a point on one of three seeds, so it is
  refused.
- `small_cnn_embedder` lost its hidden layer of 64 and defaults to 128 numbers
  instead of 16. Recall@1 on classes it never saw goes from 0.871 to 0.961 on
  MNIST and from 0.909 to 0.951 on Fashion-MNIST (semi-hard triplets).
- `recall_at_k`, and `retrieve(..., exclude=...)` for queries that come from the
  gallery.
- `retrieve` works in blocks and in float64: 2000 queries against 60000 add
  75 MiB instead of over 1400, in slightly less time, and near-duplicates are
  ordered correctly.
- Training adds 29 MiB instead of 50 on 4000 images. uint8 images,
  momentum and Adam are accepted; nan is refused, and training that diverges stops
  with an error.
- First tests.
- Needs mantissa-cnn 0.3.0 and mantissa-nn 0.2.0.

## v0.1.0

First release.
