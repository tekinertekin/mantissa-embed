# Changelog

Release notes for **mantissa-embed**, newest first: what changed, what was
measured, what did not work.

---

## v0.2.0 — unreleased

- An image could be drawn as its own positive, a triplet that teaches nothing.
  No longer. Runs with the same seed therefore differ from 0.1.0.
- `negatives="semi-hard"` and `normalize=True`. Recall@1 on trained MNIST
  classes 0.974 against 0.939 for random negatives (three runs each). Semi-hard
  without normalizing collapsed to a point on one of three seeds, so it is
  refused.
- `recall_at_k`, and `retrieve(..., exclude=...)` for queries that come from the
  gallery.
- `retrieve` works in blocks and in float64: 2000 queries against 60000 add
  103 MiB instead of over 1400, in slightly less time, and near-duplicates are
  ordered correctly.
- Training adds 29 MiB instead of 50 on 4000 images. uint8 images and momentum
  are accepted; nan is refused.
- First tests.
- Needs mantissa-cnn 0.3.0 and mantissa-nn 0.2.0.

## v0.1.0

First release.
