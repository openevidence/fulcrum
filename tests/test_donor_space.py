"""The donor-space calculation and the dimensions removed by a reference draw."""

import warnings

import numpy as np
import pandas as pd

import fulcrum
from fulcrum import abundance as ab


def test_replicated_counts_have_the_same_reference_under_treatment_reversal(monkeypatch):
    """Two arms have tied counts within arm but every cell location is distinct.

    In some draws the signed contrast spans only two directions. Including
    a third (the completion of a thin QR) removes unrelated donor noise.
    """
    rng = np.random.default_rng([94648517, 0])
    group = np.repeat(np.arange(4), [2, 2, 4, 4])
    delta = rng.integers(-11, 12, size=(len(group), 3))
    delta[group < 2] = 0
    counts = np.array([91, 89, 75, 57, 46, 42]) + np.column_stack([delta, -delta])
    label = np.concatenate([np.repeat(np.arange(6), c) for c in counts])
    donor = np.repeat(np.arange(len(group)), counts.sum(axis=1))
    centres = np.linalg.qr(rng.normal(size=(14, 14)))[0]
    z = (30 * centres[label] + rng.normal(size=(len(label), 14))).astype(np.float32)
    names = np.array([f"S{d:07d}" for d in range(len(group))])
    recorded, test = [], ab.Abundance.test

    def observe(self, *args, **kwargs):
        value = test(self, *args, **kwargs)
        recorded.append(self.low.copy())
        return value

    monkeypatch.setattr(ab.Abundance, "test", observe)
    for treatment in (group, 3 - group):
        meta = pd.DataFrame({"treatment": pd.Categorical(treatment)}, index=names)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fulcrum.fit_arrays(z, names[donor], meta, design="~ treatment", contrast="treatment",
                               labels=label, align="none", device="cpu", seed=17)
    a, b = recorded
    # Draws after the pilot are evaluated in single precision.
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)


def test_draw_projection_removes_only_the_realized_span():
    rng = np.random.default_rng(317)
    B = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    base, contrast = B[:, :2], B[:, 2:5]
    residual = ab._Apart(base, contrast)
    made = np.repeat(contrast[None], 4, axis=0)
    for j in range(4):
        made[j, :, :j] += B[:, 5:5 + j]
    for scale in (1e-12, 1.0, 1e12):
        U, rank = ab._draw_space(residual, scale * (made @ R))
        np.testing.assert_array_equal(rank, np.arange(4))
        for j, u in enumerate(U):
            actual = B[:, 5:5 + j]
            np.testing.assert_allclose(u @ u.T, actual @ actual.T, atol=1e-13)


def test_weighted_projector_square_and_grouping():
    rng = np.random.default_rng(901)
    for X in (np.zeros((13, 0)), rng.normal(size=(13, 3)),
              np.eye(7)[np.arange(13) // 2], np.eye(13)[:, :8]):
        base = np.linalg.qr(X)[0]
        P = np.eye(len(X)) - base @ base.T
        norms = np.sqrt(np.maximum(np.diag(P), 0.0))
        usable = norms > 1e-6
        same = (np.abs(P) >= (1 - 1e-6) * np.outer(norms, norms)) & np.outer(usable, usable)
        first = (same | np.eye(len(X), dtype=bool)).argmax(axis=1)
        np.testing.assert_array_equal(ab._paired_units(base), np.unique(first, return_inverse=True)[1])
        tested = np.linalg.qr(P @ rng.normal(size=(len(X), 2)))[0]
        P -= tested @ tested.T
        operator = ab._Apart(base, tested)
        w = rng.random(len(X))
        x = rng.normal(size=(7, len(X), 2))
        np.testing.assert_allclose(operator @ x, P @ x, atol=1e-13)
        np.testing.assert_allclose(operator.second(w), w @ np.square(P) @ w, atol=1e-13)


def test_reference_batches_reproduce_both_sign_streams():
    for unit in (np.arange(11), np.arange(13) // 2, np.zeros(7, dtype=int)):
        n, seed = 127, 198
        p = np.arange(1.0, len(unit) + 1)
        p /= p.sum()
        reference = np.random.default_rng(seed)
        own = reference.choice(ab._WEBB, size=(n, unit.max() + 1))[:, unit].T
        lent = reference.choice(ab._WEBB, size=(n, len(unit))).T
        who = reference.choice(len(unit), size=n, p=p)
        for step in (3, 12, 128):
            rng = np.random.default_rng(seed)
            pieces = ab._batches(rng, unit, p, n, step)
            # A pool need not consume the pieces in generation order.
            result = [piece.read(unit) for piece in reversed(pieces)][::-1]
            for target, parts in zip((own, lent, who), zip(*result)):
                np.testing.assert_array_equal(np.concatenate(parts, axis=-1), target)
            assert reference.bit_generator.state == rng.bit_generator.state
