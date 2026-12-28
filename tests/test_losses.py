"""Loss gradients against central differences, and the choice of negatives."""
import numpy as np
import pytest

from mantissa_embed.losses import (contrastive_loss_grad, l2_normalize,
                                   l2_normalize_grad, semi_hard_negatives,
                                   triplet_loss_grad)


def rows(n=6, d=4, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def numeric(loss, Z, h=1e-2):
    g = np.empty_like(Z)
    for i in np.ndindex(Z.shape):
        up, down = Z.copy(), Z.copy()
        up[i] += h
        down[i] -= h
        g[i] = (loss(up) - loss(down)) / (2 * h)
    return g


@pytest.mark.parametrize("leg", [0, 1])
def test_contrastive_gradient(leg):
    Z = [rows(seed=1), rows(seed=2)]
    same = np.array([1, 0, 1, 0, 1, 0])

    def loss(z):
        return contrastive_loss_grad(*[z if i == leg else Z[i] for i in (0, 1)],
                                     same, margin=4.0)[0]
    grads = contrastive_loss_grad(*Z, same, margin=4.0)[1:]
    assert np.allclose(grads[leg], numeric(loss, Z[leg]), atol=2e-3)


@pytest.mark.parametrize("leg", [0, 1, 2])
def test_triplet_gradient(leg):
    Z = [rows(seed=s) for s in (1, 2, 3)]
    margin = 50.0                     # every triplet active, away from the kink

    def loss(z):
        return triplet_loss_grad(*[z if i == leg else Z[i] for i in range(3)],
                                 margin)[0]
    grads = triplet_loss_grad(*Z, margin)[1:]
    assert np.allclose(grads[leg], numeric(loss, Z[leg]), atol=5e-3)


def test_satisfied_triplets_have_no_gradient():
    a = np.zeros((2, 3), dtype=np.float32)
    loss, *grads = triplet_loss_grad(a, a + 0.1, a + 5.0, margin=0.2)
    assert loss == 0.0
    assert not any(g.any() for g in grads)


def test_normalize_gradient():
    Z, w = rows(), rows(seed=5)
    U, norms = l2_normalize(Z)
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-6)
    g = l2_normalize_grad(w, U, norms)
    assert np.allclose(g, numeric(lambda z: float((l2_normalize(z)[0] * w).sum()), Z),
                       atol=2e-3)


def test_semi_hard_choice():
    # One anchor at 0 whose positive is at 2; other-class rows at 1, 3 and 7.
    ya = np.array([0, 1, 1])
    Za = np.array([[0.0], [1.0], [3.0]])
    Zp = np.array([[2.0], [7.0], [7.0]])
    assert semi_hard_negatives(Za, Zp, ya)[0] == 2            # 3: just beyond 2
    Zp[0] = 9.0                                               # nothing beyond
    assert semi_hard_negatives(Za, Zp, ya)[0] == 4            # the farthest, 7


def test_semi_hard_without_another_class_is_neutral():
    Z = rows(4)
    neg = semi_hard_negatives(Z[:2], Z[2:], np.array([3, 3]))
    assert list(neg) == [2, 3]
    _, dZa, dZp, dZn = triplet_loss_grad(Z[:2], Z[2:], Z[neg], 0.2)
    assert not dZa.any() and np.allclose(dZp + dZn, 0.0)
