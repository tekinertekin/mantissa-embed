"""Embedder: sampling, learning, search against brute force, backend parity."""
import numpy as np
import pytest

import mantissa_cnn._engine as eng
from mantissa_embed import Embedder, models
from mantissa_embed.model import _PairSampler


def _engine_ready() -> bool:
    try:
        eng.cnn_engine()
        return True
    except (ImportError, OSError):       # absent; too old is a real failure
        return False


needs_engine = pytest.mark.skipif(not _engine_ready(),
                                  reason="mantissa engine not available")


def patterns(n=60, classes=3, seed=0):
    """8x8 images: each class is a fixed random pattern plus noise."""
    base = np.random.default_rng(99).random((classes, 1, 8, 8))
    rng = np.random.default_rng(seed)
    y = np.arange(n) % classes
    X = 0.7 * base[y] + 0.3 * rng.random((n, 1, 8, 8))
    return X.astype(np.float32), y


def embedder(backend="numpy", **kw):
    return Embedder(models.small_cnn_embedder(embed_dim=4), backend=backend, **kw)


def test_sampler_partners():
    y = np.array([5, 7, 5, 9, 7, 9, 9, 5])
    s = _PairSampler(y, np.random.default_rng(0))
    a = np.tile(np.arange(len(y)), 500)
    pos, neg = s.positives(a), s.negatives(a)
    assert (y[pos] == y[a]).all() and (pos != a).all()
    assert (y[neg] != y[a]).all()
    # Every admissible partner turns up, about equally often.
    seen = np.bincount(pos[a == 3], minlength=len(y))
    assert (seen[[5, 6]] > 200).all() and seen.sum() == 500
    seen = np.bincount(neg[a == 3], minlength=len(y))
    assert (seen[[0, 1, 2, 4, 7]] > 60).all() and seen.sum() == 500


@pytest.mark.parametrize("kw", [
    dict(loss="triplet"), dict(loss="contrastive"),
    dict(loss="triplet", negatives="semi-hard", normalize=True),
    dict(loss="triplet", normalize=True)])
def test_learns_and_repeats(kw):
    X, y = patterns()
    Xte, yte = patterns(seed=1)
    a = embedder(**kw).fit(X, y, epochs=15, batch_size=16, lr=0.05)
    b = embedder(**kw).fit(X, y, epochs=15, batch_size=16, lr=0.05)
    assert a.history_ == b.history_
    assert a.history_["loss"][-1] < a.history_["loss"][0]
    assert a.recall_at_k(Xte, yte) > 0.9


def test_normalized_embeddings_have_length_one():
    X, y = patterns()
    e = embedder(normalize=True).fit(X, y, epochs=1)
    assert np.allclose(np.linalg.norm(e.embed(X), axis=1), 1.0, atol=1e-5)


def test_retrieve_matches_brute_force(monkeypatch):
    import mantissa_embed.model as m
    monkeypatch.setattr(m, "_MAX_BLOCK", 700)          # several blocks
    rng = np.random.default_rng(0)
    e = embedder().build((1, 8, 8))
    G = rng.normal(size=(200, 4)).astype(np.float32) + 100.0    # far from 0
    Q = G[:50] + 1e-3 * rng.normal(size=(50, 4)).astype(np.float32)
    D = np.linalg.norm(Q[:, None].astype(float) - G[None], axis=2)
    idx, dist = e.retrieve(Q, G, k=7)
    assert np.array_equal(idx, np.argsort(D, axis=1)[:, :7])
    assert np.allclose(dist, np.sort(D, axis=1)[:, :7], rtol=1e-5)


def test_retrieve_exclude_and_duplicates():
    e = embedder().build((1, 8, 8))
    Z = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    idx, dist = e.retrieve(Z, Z, k=1)
    assert np.array_equal(idx[:, 0], np.arange(20)) and not dist.any()
    idx, _ = e.retrieve(Z, Z, k=99, exclude=np.arange(20))
    assert idx.shape == (20, 19)
    assert not (idx == np.arange(20)[:, None]).any()


def test_single_image_queries():
    X, _ = patterns()
    e = embedder().build((1, 8, 8))
    idx, dist = e.retrieve(X[3], X, k=2)
    assert idx.shape == dist.shape == (2,)
    assert idx[0] == 3
    assert e.verify(X[0], X[0]) == 0.0
    assert e.verify(X[:5], X[5:10]).shape == (5,)


def test_uint8_images_train_like_scaled_floats():
    X, y = patterns()
    U = (X * 255).astype(np.uint8)
    a = embedder().fit(U, y, epochs=1)
    b = embedder().fit(U.astype(np.float32) / 255.0, y, epochs=1)
    assert np.array_equal(a.embed(X), b.embed(X))


def test_bad_input_is_refused():
    X, y = patterns()
    e = embedder()
    with pytest.raises(ValueError, match="at least 2 classes"):
        e.fit(X, np.zeros(60))
    with pytest.raises(ValueError, match="class 8 has <2"):
        e.fit(X, np.r_[y[:-1], 8])
    e.fit(X, y, epochs=1)
    with pytest.raises(ValueError, match="sample shape"):
        e.fit(np.zeros((60, 1, 12, 12)), y)
    with pytest.raises(ValueError, match="pairs"):
        e.verify(X[:3], X[:2])
    with pytest.raises(ValueError, match="k >= 1"):
        e.retrieve(X, X, k=0)
    X[4, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="nan"):
        e.fit(X, y)
    with pytest.raises(ValueError, match="nan"):
        e.embed(X)
    with pytest.raises(ValueError, match="semi-hard"):
        embedder(loss="contrastive", negatives="semi-hard")
    with pytest.raises(ValueError, match="normalize"):
        embedder(negatives="semi-hard")


@needs_engine
@pytest.mark.parametrize("kw", [dict(loss="triplet", normalize=True),
                                dict(loss="contrastive")])
def test_backend_parity(kw):
    X, y = patterns(n=90)
    a, b = (embedder(k, **kw).fit(X, y, epochs=2, batch_size=32, lr=0.05)
            for k in ("mantissa", "numpy"))
    assert np.allclose(a.history_["loss"], b.history_["loss"], rtol=1e-3)
    assert np.allclose(a.embed(X), b.embed(X), atol=1e-3)


def test_divergence_is_an_error():
    X, y = patterns()
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="diverged"):
        embedder(loss="contrastive").fit(X, y, epochs=5, lr=1e10)
